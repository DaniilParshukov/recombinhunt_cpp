#include "recombinhunt/experiment.hpp"
#include "recombinhunt/utils.hpp"
#include "recombinhunt/region.hpp"
#include "recombinhunt/genome_view.hpp"
#include <sstream>
#include <iomanip>
#include <iostream>
#include <cmath>
#include <algorithm>
#include <stdexcept>

namespace recombinhunt
{
    Experiment::Experiment(
        std::shared_ptr<Environment> environment,
        std::shared_ptr<CandidatesHierarchy> candidates_hierarchy,
        int min_searchable_region_length,
        int min_candidate_region_length,
        int min_l2_enclosed_region_length,
        double alt_candidate_p_value_difference,
        int alt_candidate_max_pos_distance_t)
        : env_(environment), lh_(candidates_hierarchy ? candidates_hierarchy : environment->getLineageHierarchy()), MIN_SEARCHABLE_REGION_LENGTH_TO_(min_searchable_region_length), MIN_CANDIDATE_REGION_LENGTH_(min_candidate_region_length), MIN_L2_ENCLOSED_REGION_LENGTH_(min_l2_enclosed_region_length), ALT_CANDIDATE_P_VALUE_DIFFERENCE_(alt_candidate_p_value_difference), ALT_CANDIDATE_MAX_POS_DISTANCE_T_(alt_candidate_max_pos_distance_t), L1_dir_(0)
    {
        resetInternalVariables();
    }

    // Сброс внутренних переменных
    void Experiment::resetInternalVariables()
    {
        p_merged_df_ = std::make_shared<NamedMatrix>();
        merged_df_ = std::make_shared<NamedMatrix>();
        change_probabilities_.resize(0);

        aik_.clear();
        p_values_.clear();

        L1_dir_ = 0;
        p_val_partial_models_.clear();
        best_model_key_.clear();
        best_model_label_.clear();
        discarded_model_.reset();
        flags_.clear();
        cache_.clear();
    }

    // Установка целевой последовательности
    void Experiment::setTarget(const std::vector<int> &nuc_changes)
    {
        resetInternalVariables();
        cache_.clear();
        auto seq_df = env_->sequenceNucMutations2df(nuc_changes);
        auto merged_data = env_->makeMergedDf(seq_df);
        merged_df_ = std::shared_ptr<NamedMatrix>(std::move(merged_data.matrix));
        auto prob_data = env_->probabilities(seq_df);
        p_merged_df_ = std::shared_ptr<NamedMatrix>(std::move(prob_data.pMergedDf));
        change_probabilities_ = std::move(prob_data.changeProbabilities);
        genome_view_ = GenomeView(merged_df_);
    }

    // Модель с 1 точкой разрыва
    std::pair<GenomeView, std::pair<int, int>> Experiment::model1BP(Region &L1_reg)
    {
        GenomeView gen_1BP(merged_df_);
        gen_1BP.addRegion(L1_reg);

        auto free_reg = gen_1BP.freeRegion();
        if (!free_reg.has_value())
        {
            throw std::runtime_error("No free region after adding L1");
        }

        int l_edge = free_reg->first;
        int r_edge = free_reg->second;

        int L2_search_dir = 1 - L1_reg.getSearchDir();
        bool left_to_right = (L2_search_dir == 0);

        try
        {
            CandidatesResult candidates = search_L_fixed_direction(
                *merged_df_, *p_merged_df_, change_probabilities_,
                left_to_right, l_edge, r_edge,
                MIN_CANDIDATE_REGION_LENGTH_, cache_);

            Region L2_reg = Region::fromCandidateList(
                candidates, L2_search_dir, merged_df_, l_edge, r_edge);

            gen_1BP.addRegion(L2_reg);

            if (!lh_->isTotallyDifferent(L1_reg.getDesignated(), L2_reg.getDesignated()))
            {
                flags_.push_back(ExperimentFlag::Model_1BP_L1eqL2);
            }

            try
            {
                auto extendable = gen_1BP.extendableRegions();
                fill_gap(*merged_df_, *p_merged_df_, change_probabilities_,
                         extendable.first, extendable.second);
            }
            catch (const std::exception &)
            {
                // Нет разрыва для заполнения
            }

            std::pair<int, int> added_range = {L2_reg.getPosStart(), L2_reg.getPosEnd()};
            return {std::move(gen_1BP), added_range};
        }
        catch (const std::runtime_error &e)
        {
            flags_.push_back(ExperimentFlag::Model_1BP_NoL2);
            throw;
        }
    }

    // Модель с 2 точками разрыва
    std::pair<GenomeView, std::pair<int, int>> Experiment::model2BP(Region &L1_reg)
    {
        GenomeView gen_2BP(merged_df_);
        gen_2BP.addRegion(L1_reg);

        auto free_reg = gen_2BP.freeRegion();
        if (!free_reg.has_value())
        {
            throw std::runtime_error("No free region after adding L1");
        }

        int l_edge = free_reg->first;
        int r_edge = free_reg->second;

        Region opposite_region;
        try
        {
            opposite_region = find_dual_region(*merged_df_, *p_merged_df_, change_probabilities_,
                                               L1_reg, l_edge, r_edge, cache_);

            if (opposite_region.lengthInT() < std::min(MIN_CANDIDATE_REGION_LENGTH_,
                                                       gen_2BP.lenFreeRegionOfT()))
            {
                flags_.push_back(ExperimentFlag::Model_2BP_Bad_L1_opp);
                throw std::runtime_error("Opposite region too short");
            }

            gen_2BP.addRegion(opposite_region);
        }
        catch (const std::exception &e)
        {
            flags_.push_back(ExperimentFlag::Model_2BP_Bad_L1_opp);
            throw;
        }

        free_reg = gen_2BP.freeRegion();
        if (!free_reg.has_value())
        {
            throw std::runtime_error("No free region for L2 in model 2BP");
        }

        l_edge = free_reg->first;
        r_edge = free_reg->second;

        try
        {
            auto [names, max_lik, max_pos, likes, l2_direction] = search_L(
                *merged_df_, *p_merged_df_, change_probabilities_,
                l_edge, r_edge, MIN_L2_ENCLOSED_REGION_LENGTH_, cache_);

            CandidatesResult candidates = std::make_tuple(names, max_lik, max_pos, likes);
            Region L2_enclosed_reg = Region::fromCandidateList(
                candidates, l2_direction, merged_df_, l_edge, r_edge);

            if (L2_enclosed_reg.lengthInT() < MIN_L2_ENCLOSED_REGION_LENGTH_)
            {
                if (gen_2BP.lenFreeRegionOfT() < MIN_L2_ENCLOSED_REGION_LENGTH_)
                {
                    flags_.push_back(ExperimentFlag::Model_2BP_NotEnoughSpace_ForL2);
                }
                flags_.push_back(ExperimentFlag::Model_2BP_Bad_L2);
                throw std::runtime_error("L2 region too short");
            }

            gen_2BP.addRegion(L2_enclosed_reg);

            if (!lh_->isTotallyDifferent(L1_reg.getDesignated(), L2_enclosed_reg.getDesignated()))
            {
                flags_.push_back(ExperimentFlag::Model_2BP_L1eqL2);
            }

            try
            {
                auto extendable = gen_2BP.extendableRegions();
                fill_gap(*merged_df_, *p_merged_df_, change_probabilities_,
                         extendable.first, extendable.second);
            }
            catch (const std::exception &)
            {
                // Нет разрыва для заполнения
            }

            int min_start = std::min(opposite_region.getPosStart(), L2_enclosed_reg.getPosStart());
            int max_end = std::max(opposite_region.getPosEnd(), L2_enclosed_reg.getPosEnd());
            std::pair<int, int> added_range = {min_start, max_end};

            return {gen_2BP, added_range};
        }
        catch (const std::runtime_error &e)
        {
            flags_.push_back(ExperimentFlag::Model_2BP_NoL2);
            throw;
        }
    }

    // Запуск эксперимента
    Experiment &Experiment::run(bool merge_when_L1eqL2, bool save_discarded_model)
    {
        
        CandidatesResultWithDir l1_result;
        
        try {
            l1_result = search_L(
                *merged_df_, *p_merged_df_, change_probabilities_,
                0, merged_df_->data.rows(), MIN_CANDIDATE_REGION_LENGTH_, cache_);
        } catch (const std::runtime_error &e) {
            try {
                l1_result = search_L(
                    *merged_df_, *p_merged_df_, change_probabilities_,
                    0, merged_df_->data.rows(), 0, cache_);
            } catch (const std::runtime_error &e2) {
                throw;
            }
        }
        
        auto [names, max_lik, max_pos, likes, direction] = l1_result;
        CandidatesResult candidates = std::make_tuple(names, max_lik, max_pos, likes);
        Region L1_reg = Region::fromCandidateList(candidates, direction, merged_df_);
        L1_dir_ = L1_reg.getSearchDir();
        
        // Проверка на SingleCandidateGenome
        GenomeView single_candidate_genome(merged_df_);
        single_candidate_genome.addRegion(L1_reg);
        
        // Проверяем, достаточно ли свободных мутаций для поиска L2
        bool not_enough_space = (single_candidate_genome.lenFreeRegionOfT() < MIN_SEARCHABLE_REGION_LENGTH_TO_);
        bool no_candidate_with_enough_mutations = false;
        
        if (!not_enough_space) {
            auto free_changes = single_candidate_genome.freeChangesOfT();
            no_candidate_with_enough_mutations = (free_changes.size() < static_cast<size_t>(MIN_CANDIDATE_REGION_LENGTH_));
        }
        
        // Если L1 слишком короткий или нет места для L2 — SingleCandidateGenome
        if (L1_reg.lengthInT() < MIN_CANDIDATE_REGION_LENGTH_ || 
            not_enough_space || 
            no_candidate_with_enough_mutations) {
            
            if (not_enough_space) {
                flags_.push_back(ExperimentFlag::NotEnoughSpaceAfterL1);
            }
            if (no_candidate_with_enough_mutations) {
                flags_.push_back(ExperimentFlag::NoCandidateWith3TargetMutationsAfterL1);
            }
            flags_.push_back(ExperimentFlag::SingleCandidateGenome);
            
            L1_reg.extend();
            genome_view_ = std::move(single_candidate_genome);
            
            // Пост-обработка
            auto &regions = genome_view_.getRegions();
            update_region_p_values(*merged_df_, *p_merged_df_, change_probabilities_, regions, cache_);
            
            for (auto &region : regions) {
                region.saveAlternativeCandidatesInSameBranch(lh_.get());
            }
            
            for (auto &region : regions) {
                std::vector<std::vector<std::string>> filter_lists;
                filter_lists.push_back(region.alternativeCandidatesWithPValueAbove(ALT_CANDIDATE_P_VALUE_DIFFERENCE_));
                filter_lists.push_back(region.alternativeCandidatesWithMaxLikelihoodPosTDistanceBelow(ALT_CANDIDATE_MAX_POS_DISTANCE_T_));
                filter_lists.push_back(region.alternativeCandidatesInSameBranch(lh_.get()));
                region.setGoodAlternativeCandidatesFromMultipleLists(filter_lists);
            }
            
            auto [aik_result, p_values_result] = aik_p_values(*merged_df_, *p_merged_df_, change_probabilities_, regions);
            aik_ = aik_result;
            p_values_ = p_values_result;
            
            return *this;
        }

        // Нормальный случай — ищем рекомбинацию (1BP или 2BP)
        try {
            std::optional<GenomeView> genome_1BP;
            std::optional<GenomeView> genome_2BP;
            std::optional<std::pair<int, int>> new_reg_1BP_range;
            std::optional<std::pair<int, int>> new_reg_2BP_range;
            
            try {
                auto [gen, range] = model1BP(L1_reg);
                genome_1BP = std::move(gen);
                new_reg_1BP_range = range;
            } catch (const std::runtime_error &) {
                flags_.push_back(ExperimentFlag::Model_1BP_NoL2);
            }
            
            try {
                auto [gen, range] = model2BP(L1_reg);
                genome_2BP = std::move(gen);
                new_reg_2BP_range = range;
            } catch (const std::runtime_error &) {
                // Флаги уже установлены внутри model2BP
            }
            
            // Выбор лучшей модели
            if (!genome_1BP.has_value() && !genome_2BP.has_value()) {
                throw std::runtime_error("Neither 1BP nor 2BP models could be built");
            } else if (!genome_1BP.has_value() && genome_2BP.has_value()) {
                genome_view_ = std::move(*genome_2BP);
            } else if (genome_1BP.has_value() && !genome_2BP.has_value()) {
                genome_view_ = std::move(*genome_1BP);
            } else {
                int new_reg_l_edge = std::min(new_reg_1BP_range->first, new_reg_2BP_range->first);
                int new_reg_r_edge = std::max(new_reg_1BP_range->second, new_reg_2BP_range->second);
                
                double aic_1BP = aic_on_range(*merged_df_, *p_merged_df_, change_probabilities_,
                                            genome_1BP->getRegions(), new_reg_l_edge, new_reg_r_edge, cache_);
                double aic_2BP = aic_on_range(*merged_df_, *p_merged_df_, change_probabilities_,
                                            genome_2BP->getRegions(), new_reg_l_edge, new_reg_r_edge, cache_);
                
                p_val_partial_models_["1BP vs 2BP"] = compare_aik(aic_1BP, aic_2BP);
                p_val_partial_models_["2BP vs 1BP"] = compare_aik(aic_2BP, aic_1BP);
                
                if (p_val_partial_models_["2BP vs 1BP"] < p_val_partial_models_["1BP vs 2BP"]) {
                    flags_.push_back(ExperimentFlag::Model_2BP_Best);
                    genome_view_ = genome_2BP.value();
                    best_model_key_ = "2BP vs 1BP";
                    if (save_discarded_model) {
                        discarded_model_ = genome_1BP;
                    }
                } else {
                    flags_.push_back(ExperimentFlag::Model_1BP_Best);
                    genome_view_ = genome_1BP.value();
                    best_model_key_ = "1BP vs 2BP";
                    if (save_discarded_model) {
                        discarded_model_ = genome_2BP;
                    }
                }
            }
            
            if (merge_when_L1eqL2 && designated_candidates_in_same_hierarchy_branch(genome_view_, *lh_)) {
                throw std::runtime_error("L1 and L2 are in same branch, merging");
            }
            
        } catch (const std::runtime_error &e) {
            flags_.push_back(ExperimentFlag::SingleCandidateGenome);
            
            L1_reg.extend();
            genome_view_ = std::move(single_candidate_genome);
        }

        // Общая пост-обработка
        auto &regions = genome_view_.getRegions();
        
        update_region_p_values(*merged_df_, *p_merged_df_, change_probabilities_, regions, cache_);
        
        for (auto &region : regions) {
            region.saveAlternativeCandidatesInSameBranch(lh_.get());
        }
        
        for (auto &region : regions) {
            std::vector<std::vector<std::string>> filter_lists;
            filter_lists.push_back(region.alternativeCandidatesWithPValueAbove(ALT_CANDIDATE_P_VALUE_DIFFERENCE_));
            filter_lists.push_back(region.alternativeCandidatesWithMaxLikelihoodPosTDistanceBelow(ALT_CANDIDATE_MAX_POS_DISTANCE_T_));
            filter_lists.push_back(region.alternativeCandidatesInSameBranch(lh_.get()));
            region.setGoodAlternativeCandidatesFromMultipleLists(filter_lists);
        }
        
        auto [aik_result, p_values_result] = aik_p_values(*merged_df_, *p_merged_df_, change_probabilities_, regions);
        aik_ = aik_result;
        p_values_ = p_values_result;

        return *this;
    }

    // Форматирование p-value
    std::string Experiment::formatPValue(double val)
    {
        std::stringstream ss;
        ss << std::scientific << std::setprecision(2) << val;
        return ss.str();
    }

    // Получение названий флагов
    std::vector<std::string> Experiment::getFlagNames() const
    {
        std::vector<std::string> names;
        for (auto flag : flags_)
        {
            switch (flag)
            {
            case ExperimentFlag::NotEnoughSpaceAfterL1:
                names.push_back("NotEnoughSpaceAfterL1");
                break;
            case ExperimentFlag::NoCandidateWith3TargetMutationsAfterL1:
                names.push_back("NoCandidateWith3TargetMutationsAfterL1");
                break;
            case ExperimentFlag::SingleCandidateGenome:
                names.push_back("SingleCandidateGenome");
                break;
            case ExperimentFlag::Model_1BP_NoL2:
                names.push_back("Model_1BP_NoL2");
                break;
            case ExperimentFlag::Model_1BP_Best:
                names.push_back("Model_1BP_Best");
                break;
            case ExperimentFlag::Model_1BP_L1eqL2:
                names.push_back("Model_1BP_L1eqL2");
                break;
            case ExperimentFlag::Model_2BP_Bad_L1_opp:
                names.push_back("Model_2BP_Bad_L1_opp");
                break;
            case ExperimentFlag::Model_2BP_NoL2:
                names.push_back("Model_2BP_NoL2");
                break;
            case ExperimentFlag::Model_2BP_Bad_L2:
                names.push_back("Model_2BP_Bad_L2");
                break;
            case ExperimentFlag::Model_2BP_Best:
                names.push_back("Model_2BP_Best");
                break;
            case ExperimentFlag::Model_2BP_NotEnoughSpace_ForL2:
                names.push_back("Model_2BP_NotEnoughSpace_ForL2");
                break;
            case ExperimentFlag::Model_2BP_L1eqL2:
                names.push_back("Model_2BP_L1eqL2");
                break;
            }
        }
        return names;
    }

    std::string Experiment::toString() const
    {
        std::stringstream ss;

        ss << genome_view_.toString() << "\n";

        ss << "AIK : ";
        bool first = true;
        for (const auto &[key, value] : aik_)
        {
            if (!first)
                ss << "       ";
            ss << key << " : " << std::fixed << std::setprecision(2) << value << "\n";
            first = false;
        }

        ss << "p_values : ";
        first = true;
        for (const auto &[key, value] : p_values_)
        {
            if (!first)
                ss << "          ";
            ss << key << " : " << formatPValue(value) << "\n";
            first = false;
        }

        auto flag_names = getFlagNames();
        if (!flag_names.empty())
        {
            ss << "flags : ";
            for (size_t i = 0; i < flag_names.size(); ++i)
            {
                if (i > 0)
                    ss << ", ";
                ss << flag_names[i];
            }
            ss << "\n";
        }

        return ss.str();
    }

    bool Experiment::shouldMergeRegions() const
    {
        return false;
    }

    void Experiment::buildPositionMapping()
    {
        // Вспомогательный метод, может быть пустым
    }

} // namespace recombinhunt