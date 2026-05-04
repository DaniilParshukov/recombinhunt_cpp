#include "recombinhunt/region.hpp"
#include "recombinhunt/environment.hpp"
#include "recombinhunt/utils.hpp"
#include <algorithm>
#include <sstream>
#include <iomanip>
#include <cmath>
#include <stdexcept>
#include <Eigen/Dense>

namespace recombinhunt
{

    Region::Region(NamedMatrixPtr merged_df)
        : merged_df(merged_df), pos_start_(0), pos_end_(0), t_pos_start_(0), t_pos_end_(0), genomic_start_(0), genomic_end_(0), search_dir_(0), master_region_(nullptr)
    {

        logp_values_ = Eigen::MatrixXd::Zero(merged_df->data.rows(), 0);
    }

    Region Region::fromCandidateList(
        const CandidatesResult &candidates,
        int direction,
        NamedMatrixPtr merged_df,
        std::optional<int> l_edge_pos,
        std::optional<int> r_edge_pos)
    {

        const auto &[names, max_likelihood_v, max_pos, logp_values] = candidates;

        Region region(merged_df);

        // Установка границ
        if (direction == 0)
        {
            region.setPosStart(l_edge_pos.value_or(0));
            region.setPosEnd(max_pos[0] + 1);
        }
        else
        {
            region.setPosStart(max_pos[0]);
            region.setPosEnd(r_edge_pos.value_or(region.merged_df->data.rows()));
        }

        // Установка данных
        region.designated_ = names[0];
        region.candidates_ = names;
        region.pos_max_ = max_pos;
        region.max_likelihood_value_.resize(max_likelihood_v.size());
        for (int i = 0; i < max_likelihood_v.size(); ++i)
        {
            region.max_likelihood_value_[i] = max_likelihood_v(i);
        }
        region.search_dir_ = direction;
        region.logp_values_ = logp_values;

        // Альтернативные кандидаты
        if (names.size() > 1)
        {
            region.alternative_candidates_.assign(names.begin() + 1, names.end());
        }

        // Конвертация позиций в координаты t
        region.pos_max_t_.resize(max_pos.size());
        const auto &seq_change = merged_df->getSeqChange();
        for (size_t i = 0; i < max_pos.size(); ++i)
        {
            region.pos_max_t_[i] = convertPosToT(max_pos[i], seq_change);
        }

        return region;
    }

    Region Region::fromSingleCandidate(
        const std::string &name,
        double max_likelihood,
        int max_pos,
        const Eigen::VectorXd &logp_values,
        int direction,
        NamedMatrixPtr merged_df,
        std::optional<int> l_edge_pos,
        std::optional<int> r_edge_pos)
    {

        Region region(merged_df);

        // Установка границ
        if (direction == 0)
        {
            region.setPosStart(l_edge_pos.value_or(0));
            region.setPosEnd(max_pos + 1);
        }
        else
        {
            region.setPosStart(max_pos);
            region.setPosEnd(r_edge_pos.value_or(region.merged_df->data.rows()));
        }

        // Установка данных
        region.designated_ = name;
        region.candidates_ = {name};
        region.alternative_candidates_.clear();
        region.pos_max_ = {max_pos};
        region.max_likelihood_value_ = {max_likelihood};
        region.search_dir_ = direction;

        // Преобразование logp_values в матрицу (n x 1)
        region.logp_values_ = Eigen::MatrixXd(logp_values.size(), 1);
        region.logp_values_.col(0) = logp_values;

        // Конвертация позиций в координаты t
        const auto &seq_change = merged_df->getSeqChange();
        region.pos_max_t_.clear();
        region.pos_max_t_.push_back(convertPosToT(max_pos, seq_change));

        return region;
    }

    void Region::updateTPosStart()
    {
        const auto &seq_change = merged_df->getSeqChange();
        int n_positions = merged_df->data.rows();

        // Находим первый индекс изменения target >= pos_start_
        int t_change_pos_idx_start = n_positions;
        for (int i = pos_start_; i < n_positions; ++i)
        {
            if (seq_change(i))
            {
                t_change_pos_idx_start = i;
                break;
            }
        }

        // Суммируем все изменения target до этого индекса
        t_pos_start_ = 0;
        for (int i = 0; i < t_change_pos_idx_start; ++i)
        {
            t_pos_start_ += seq_change(i);
        }
    }

    void Region::updateTPosEnd()
    {
        const auto &seq_change = merged_df->getSeqChange();
        int n_positions = merged_df->data.rows();

        // Находим первый индекс изменения target >= pos_end_
        int t_change_pos_idx_stop = n_positions;
        for (int j = pos_end_; j < n_positions; ++j)
        {
            if (seq_change(j))
            {
                t_change_pos_idx_stop = j;
                break;
            }
        }

        // Суммируем все изменения target до этого индекса
        t_pos_end_ = 0;
        for (int i = 0; i < t_change_pos_idx_stop; ++i)
        {
            t_pos_end_ += seq_change(i);
        }
    }

    void Region::updateGenomicStart()
    {
        int merg_pos_col = merged_df->getColIndex("merg_pos");
        if (merg_pos_col < 0)
        {
            merg_pos_col = static_cast<int>(merged_df->col_names.size()) - 2;
        }

        if (pos_start_ >= 0 && pos_start_ < merged_df->data.rows())
        {
            genomic_start_ = static_cast<int>(merged_df->data(pos_start_, merg_pos_col));
        }
    }

    void Region::updateGenomicEnd()
    {
        int merg_pos_col = merged_df->getColIndex("merg_pos");
        if (merg_pos_col < 0)
        {
            merg_pos_col = static_cast<int>(merged_df->col_names.size()) - 2;
        }

        int n_positions = merged_df->data.rows();

        if (pos_end_ == n_positions)
        {
            // Регион доходит до конца генома
            if (n_positions > 0)
            {
                genomic_end_ = static_cast<int>(merged_df->data(n_positions - 1, merg_pos_col)) + 1;
            }
        }
        else if (pos_end_ >= 0 && pos_end_ < n_positions)
        {
            genomic_end_ = static_cast<int>(merged_df->data(pos_end_, merg_pos_col));
        }
    }

    void Region::setPosStart(int new_pos)
    {
        pos_start_ = new_pos;
        updateTPosStart();
        updateGenomicStart();
    }

    void Region::setPosEnd(int new_pos)
    {
        pos_end_ = new_pos;
        updateTPosEnd();
        updateGenomicEnd();
    }

    void Region::extend()
    {
        setPosStart(0);
        setPosEnd(merged_df->data.rows());
    }

    // ============================================================================
    // lengthInT
    // ============================================================================

    int Region::lengthInT() const
    {
        const auto &seq_change = merged_df->getSeqChange();
        int length = 0;
        for (int i = pos_start_; i < pos_end_; ++i)
        {
            length += seq_change(i);
        }
        return length;
    }

    // ============================================================================
    // maskWhereOccupied
    // ============================================================================

    Eigen::VectorXi Region::maskWhereOccupied() const
    {
        Eigen::VectorXi region_mask = Eigen::VectorXi::Zero(merged_df->data.rows());
        region_mask.segment(pos_start_, pos_end_ - pos_start_).setOnes();
        return region_mask;
    }

    void Region::setGoodAlternativeCandidates(const std::vector<std::string> &good_list)
    {
        for (const auto &g : good_list)
        {
            if (std::find(alternative_candidates_.begin(), alternative_candidates_.end(), g) == alternative_candidates_.end())
            {
                throw std::invalid_argument("Proposed 'good' alternative candidate " + g +
                                            " is not an alternative candidate of this region.");
            }
        }
        good_alternative_candidates_ = good_list;
    }

    void Region::setGoodAlternativeCandidatesFromMultipleLists(
        const std::vector<std::vector<std::string>> &multiple_lists)
    {

        good_alternative_candidates_.clear();
        for (const auto &c : alternative_candidates_)
        {
            bool in_all_lists = true;
            for (const auto &lst : multiple_lists)
            {
                if (std::find(lst.begin(), lst.end(), c) == lst.end())
                {
                    in_all_lists = false;
                    break;
                }
            }
            if (in_all_lists)
            {
                good_alternative_candidates_.push_back(c);
            }
        }
    }

    Eigen::Ref<const Eigen::VectorXd> Region::likelihoodValuesRef(const std::optional<std::string>& candidate) const
    {
        int idx = indexOfCandidate(candidate);
        return logp_values_.col(idx);
    }

    const double *Region::likelihoodData(const std::optional<std::string> &candidate) const
    {
        int idx = indexOfCandidate(candidate);
        return logp_values_.col(idx).data();
    }

    Eigen::Map<const Eigen::VectorXd> Region::likelihoodSegment(
        int start,
        int size,
        const std::optional<std::string> &candidate) const
    {

        int idx = indexOfCandidate(candidate);
        return Eigen::Map<const Eigen::VectorXd>(
            logp_values_.col(idx).data() + start,
            size);
    }

    double Region::candidateMaxLikelihood(const std::optional<std::string> &candidate) const
    {
        int idx = indexOfCandidate(candidate);
        return max_likelihood_value_[idx];
    }

    int Region::candidateMaxLikelihoodPosT(const std::optional<std::string> &candidate, bool include_master_region) const
    {
        try
        {
            int idx = indexOfCandidate(candidate);
            return pos_max_t_[idx];
        }
        catch (const std::out_of_range &e)
        {
            if (include_master_region)
            {
                const Region *master = getMasterRegion();
                if (master != this)
                {
                    return master->candidateMaxLikelihoodPosT(candidate, include_master_region);
                }
            }
            throw;
        }
    }

    double Region::candidateLikelihoodAtDirEnd(const std::optional<std::string> &alternative_candidate) const
    {
        checkIsValidCandidate(alternative_candidate);
        std::string cand = alternative_candidate.value_or(designated_);
        auto it = candidates_similarity_stats_.find(cand);
        if (it != candidates_similarity_stats_.end())
        {
            return std::get<0>(it->second);
        }
        return 0.0;
    }

    int Region::candidateMaxLikelihoodPosTDistanceToDesignated(const std::string &candidate, bool include_master_region) const
    {
        try
        {
            int idx = indexOfCandidate(candidate);
            return pos_max_t_[0] - pos_max_t_[idx];
        }
        catch (const std::out_of_range &e)
        {
            if (include_master_region)
            {
                const Region *master = getMasterRegion();
                if (master != this)
                {
                    return master->candidateMaxLikelihoodPosTDistanceToDesignated(candidate, include_master_region);
                }
            }
            throw;
        }
    }

    std::vector<std::string> Region::alternativeCandidatesWithMaxLikelihoodPosTDistanceBelow(int threshold_value) const
    {
        const Region *reference_region = getMasterRegion();

        std::vector<std::string> result;
        for (const auto &c : reference_region->alternative_candidates_)
        {
            int distance = reference_region->candidateMaxLikelihoodPosTDistanceToDesignated(c);
            if (std::abs(distance) <= threshold_value)
            {
                result.push_back(c);
            }
        }
        return result;
    }

    double Region::candidateAIC(const std::string &alternative_candidate) const
    {
        checkIsValidCandidate(alternative_candidate);
        std::string cand = alternative_candidate.empty() ? designated_ : alternative_candidate;
        auto it = candidates_similarity_stats_.find(cand);
        if (it != candidates_similarity_stats_.end())
        {
            return std::get<1>(it->second);
        }
        return 0.0;
    }

    double Region::candidatePValue(const std::string &alternative_candidate) const
    {
        checkIsValidCandidate(alternative_candidate);
        std::string cand = alternative_candidate.empty() ? designated_ : alternative_candidate;
        auto it = candidates_similarity_stats_.find(cand);
        if (it != candidates_similarity_stats_.end())
        {
            return std::get<2>(it->second);
        }
        return 0.0;
    }

    std::vector<std::string> Region::alternativeCandidatesWithPValueAbove(double threshold_value) const
    {
        const Region *reference_region = getMasterRegion();

        std::vector<std::string> result;
        for (const auto &c : reference_region->alternative_candidates_)
        {
            double p_val = reference_region->candidatePValue(c);
            if (p_val >= threshold_value)
            {
                result.push_back(c);
            }
        }
        return result;
    }

    void Region::saveAlternativeCandidatesInSameBranch(CandidatesHierarchy *lineage_hierarchy)
    {
        if (lineage_hierarchy == nullptr)
        {
            alternative_candidates_in_same_branch_ = alternative_candidates_;
            return;
        }

        std::vector<std::string> result;
        for (const auto &c : alternative_candidates_)
        {
            // Используем hierarchyDistance для проверки
            if (lineage_hierarchy->hierarchyDistance(designated_, c) < 3)
            {
                result.push_back(c);
            }
        }
        alternative_candidates_in_same_branch_ = result;
    }

    std::vector<std::string> Region::alternativeCandidatesInSameBranch(CandidatesHierarchy *lineage_hierarchy)
    {
        if (!alternative_candidates_in_same_branch_.has_value() && lineage_hierarchy == nullptr)
        {
            throw std::invalid_argument("Non initialized variable. First, either call "
                                        "saveAlternativeCandidatesInSameBranch() or pass lineage_hierarchy as argument");
        }
        else if (lineage_hierarchy != nullptr && !alternative_candidates_in_same_branch_.has_value())
        {
            saveAlternativeCandidatesInSameBranch(lineage_hierarchy);
        }
        return alternative_candidates_in_same_branch_.value_or(std::vector<std::string>());
    }

    void Region::saveAlternativeCandidatesInSameTree(CandidatesHierarchy *lineage_hierarchy)
    {
        if (lineage_hierarchy == nullptr)
        {
            alternative_candidates_in_same_tree_ = alternative_candidates_;
            return;
        }

        // Находим самого дальнего предка
        std::string ancestor = lineage_hierarchy->farthestAncestorInList(designated_, alternative_candidates_);

        std::vector<std::string> result;
        for (const auto &c : alternative_candidates_)
        {
            if (lineage_hierarchy->hierarchyDistance(ancestor, c) < 3)
            {
                result.push_back(c);
            }
        }
        alternative_candidates_in_same_tree_ = result;
    }

    std::vector<std::string> Region::alternativeCandidatesInSameTree(CandidatesHierarchy *lineage_hierarchy)
    {
        if (!alternative_candidates_in_same_tree_.has_value() && lineage_hierarchy == nullptr)
        {
            throw std::invalid_argument("Non initialized variable. First, either call "
                                        "saveAlternativeCandidatesInSameTree() or pass lineage_hierarchy as argument");
        }
        else if (lineage_hierarchy != nullptr && !alternative_candidates_in_same_tree_.has_value())
        {
            saveAlternativeCandidatesInSameTree(lineage_hierarchy);
        }
        return alternative_candidates_in_same_tree_.value_or(std::vector<std::string>());
    }

    void Region::setMasterRegion(const Region *region)
    {
        master_region_ = const_cast<Region *>(region);
    }

    const Region *Region::getMasterRegion() const
    {
        return master_region_ != nullptr ? master_region_ : this;
    }

    int Region::indexOfCandidate(const std::optional<std::string> &alternative_candidate) const
    {
        if (candidates_.empty())
        {
            throw std::out_of_range("Region doesn't have any assigned candidate.");
        }

        if (!alternative_candidate.has_value() || alternative_candidate->empty())
        {
            return 0;
        }

        auto it = std::find(candidates_.begin(), candidates_.end(), alternative_candidate.value());
        if (it == candidates_.end())
        {
            throw std::out_of_range("The argument (" + alternative_candidate.value() +
                                    ") is not a candidate for this region.");
        }
        return static_cast<int>(std::distance(candidates_.begin(), it));
    }

    void Region::checkIsValidCandidate(const std::optional<std::string> &candidate) const
    {
        if (candidates_.empty())
        {
            throw std::invalid_argument("Region doesn't have any assigned candidate.");
        }

        if (candidate.has_value() && !candidate->empty())
        {
            if (std::find(candidates_.begin(), candidates_.end(), candidate.value()) == candidates_.end())
            {
                throw std::invalid_argument("The argument (" + candidate.value() +
                                            ") is not a candidate for this region.");
            }
        }
    }

    std::string Region::describe() const
    {
        std::stringstream ss;
        ss << "pos_start_in_t: " << t_pos_start_ + 1 << "\n";
        ss << "pos_end_in_t: " << t_pos_end_ << "\n";
        ss << "designated: " << designated_ << "\n";
        ss << "good alternative candidates: ";
        for (size_t i = 0; i < good_alternative_candidates_.size(); ++i)
        {
            if (i > 0)
                ss << ", ";
            ss << good_alternative_candidates_[i];
        }
        if (good_alternative_candidates_.empty())
        {
            ss << "none";
        }
        return ss.str();
    }

    std::string Region::toString() const
    {
        std::stringstream ss;
        ss << "Region(designated=" << designated_
           << ", pos_start=" << pos_start_
           << ", pos_end=" << pos_end_
           << ", t_pos_start=" << t_pos_start_
           << ", t_pos_end=" << t_pos_end_
           << ", search_dir=" << search_dir_
           << ", num_candidates=" << candidates_.size()
           << ")";
        return ss.str();
    }

    int Region::convertPosToT(int pos_start, const Eigen::VectorXd &seq_change)
    {
        // Находим первый индекс изменения >= pos_start
        int t_change_pos_idx_start = seq_change.size();
        for (int i = pos_start; i < seq_change.size(); ++i)
        {
            if (seq_change(i) > 0.5)
            {
                t_change_pos_idx_start = i;
                break;
            }
        }

        // Суммируем изменения до найденного индекса
        int t_pos_start = 0;
        for (int i = 0; i < t_change_pos_idx_start; ++i)
        {
            if (seq_change(i) > 0.5)
            {
                t_pos_start++;
            }
        }
        return t_pos_start;
    }

} // namespace recombinhunt