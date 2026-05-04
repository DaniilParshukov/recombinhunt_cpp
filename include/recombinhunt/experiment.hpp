#ifndef RECOMBINHUNT_EXPERIMENT_H
#define RECOMBINHUNT_EXPERIMENT_H

#include "recombinhunt/region.hpp"
#include "recombinhunt/genome_view.hpp"
#include "recombinhunt/environment.hpp"
#include "recombinhunt/types.hpp"
#include <string>
#include <vector>
#include <memory>
#include <unordered_map>
#include <optional>

namespace recombinhunt
{

    /**
     * Параметры по умолчанию для эксперимента
     */
    struct DefaultParams
    {
        static constexpr int MIN_SEARCHABLE_REGION_LENGTH_TO = 3;
        static constexpr int MIN_CANDIDATE_REGION_LENGTH = 3;
        static constexpr int MIN_L2_ENCLOSED_REGION_LENGTH = 2;
        static constexpr double ALT_CANDIDATE_P_VALUE_DIFFERENCE = 1e-05;
        static constexpr int ALT_CANDIDATE_MAX_POS_DISTANCE_T = 1;
    };

    /**
     * Флаги для отслеживания состояния эксперимента
     */
    enum class ExperimentFlag
    {
        NotEnoughSpaceAfterL1,
        NoCandidateWith3TargetMutationsAfterL1,
        SingleCandidateGenome,
        Model_1BP_NoL2,
        Model_1BP_Best,
        Model_1BP_L1eqL2,
        Model_2BP_Bad_L1_opp,
        Model_2BP_NoL2,
        Model_2BP_Bad_L2,
        Model_2BP_Best,
        Model_2BP_NotEnoughSpace_ForL2,
        Model_2BP_L1eqL2
    };

    /**
     * Главный класс эксперимента
     */
    class Experiment
    {
    public:
        Experiment(
            std::shared_ptr<Environment> environment,
            std::shared_ptr<CandidatesHierarchy> candidates_hierarchy = nullptr,
            int min_searchable_region_length = DefaultParams::MIN_SEARCHABLE_REGION_LENGTH_TO,
            int min_candidate_region_length = DefaultParams::MIN_CANDIDATE_REGION_LENGTH,
            int min_l2_enclosed_region_length = DefaultParams::MIN_L2_ENCLOSED_REGION_LENGTH,
            double alt_candidate_p_value_difference = DefaultParams::ALT_CANDIDATE_P_VALUE_DIFFERENCE,
            int alt_candidate_max_pos_distance_t = DefaultParams::ALT_CANDIDATE_MAX_POS_DISTANCE_T);

        void setTarget(const std::vector<int> &nuc_changes);

        Experiment &run(bool merge_when_L1eqL2 = false, bool save_discarded_model = false);

        const GenomeView &getGenomeView() const { return genome_view_; }
        const std::unordered_map<std::string, double> &getAik() const { return aik_; }
        const std::unordered_map<std::string, double> &getPValues() const { return p_values_; }
        const std::vector<ExperimentFlag> &getFlags() const { return flags_; }

        std::string toString() const;
        std::vector<std::string> getFlagNames() const;

        /**
         * Сохраняет состояние эксперимента до run().
         * Используется для валидации с Python версией.
         */
        void dumpState(const std::string& output_dir) const;

        /**
         * Запускает эксперимент и сохраняет все результаты.
         * Используется для валидации с Python версией.
         */
        void runAndDump(const std::string& output_dir);

    private:
        Cache cache_;

        std::shared_ptr<Environment> env_;
        std::shared_ptr<CandidatesHierarchy> lh_;

        // Параметры
        int MIN_SEARCHABLE_REGION_LENGTH_TO_;
        int MIN_CANDIDATE_REGION_LENGTH_;
        int MIN_L2_ENCLOSED_REGION_LENGTH_;
        double ALT_CANDIDATE_P_VALUE_DIFFERENCE_;
        int ALT_CANDIDATE_MAX_POS_DISTANCE_T_;

        // Внутренние данные
        NamedMatrixPtr p_merged_df_;
        NamedMatrixPtr merged_df_;

        Eigen::VectorXd change_probabilities_; // глобальные вероятности
        GenomeView genome_view_;               // результат

        // Результаты статистики
        std::unordered_map<std::string, double> aik_;
        std::unordered_map<std::string, double> p_values_;

        // Состояние эксперимента
        int L1_dir_;
        std::unordered_map<std::string, double> p_val_partial_models_;
        std::string best_model_key_;
        std::string best_model_label_;
        std::optional<GenomeView> discarded_model_;
        std::vector<ExperimentFlag> flags_;

        // Вспомогательные методы
        void resetInternalVariables();
        std::pair<GenomeView, std::pair<int, int>> model1BP(Region &L1_reg);
        std::pair<GenomeView, std::pair<int, int>> model2BP(Region &L1_reg);
        static std::string formatPValue(double val);
        bool shouldMergeRegions() const;
        void buildPositionMapping();
    };

} // namespace recombinhunt

#endif // RECOMBINHUNT_EXPERIMENT_H