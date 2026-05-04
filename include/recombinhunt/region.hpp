#ifndef RECOMBINHUNT_REGION_H
#define RECOMBINHUNT_REGION_H

#include "recombinhunt/types.hpp"
#include <string>
#include <vector>
#include <unordered_map>
#include <tuple>
#include <memory>
#include <optional>
#include <Eigen/Dense>

namespace recombinhunt
{
    class CandidatesHierarchy;

    /**
     * Представляет непрерывный участок генома, ассоциированный с определенной линией.
     */
    class Region
    {
    public:
        Region() = default;
        explicit Region(NamedMatrixPtr merged_df);

        /**
         * Создает регион из списка кандидатов (как в from_candidate_list)
         */
        static Region fromCandidateList(
            const CandidatesResult &candidates,
            int direction,
            NamedMatrixPtr merged_df,
            std::optional<int> l_edge_pos = std::nullopt,
            std::optional<int> r_edge_pos = std::nullopt);

        /**
         * Создает регион из одного кандидата (как в from_single_candidate)
         */
        static Region fromSingleCandidate(
            const std::string &name,
            double max_likelihood,
            int max_pos,
            const Eigen::VectorXd &logp_values,
            int direction,
            NamedMatrixPtr merged_df,
            std::optional<int> l_edge_pos = std::nullopt,
            std::optional<int> r_edge_pos = std::nullopt);

        // Методы управления границами
        void setPosStart(int new_pos);
        void setPosEnd(int new_pos);
        void extend();

        // Геттеры для границ
        int getPosStart() const { return pos_start_; }
        int getPosEnd() const { return pos_end_; }
        int getTPosStart() const { return t_pos_start_; }
        int getTPosEnd() const { return t_pos_end_; }
        int getGenomicStart() const { return genomic_start_; }
        int getGenomicEnd() const { return genomic_end_; }

        // Сеттеры для геномных границ (нужен для updateTrueGenomicEnd)
        void setGenomicStart(int start) { genomic_start_ = start; }
        void setGenomicEnd(int end) { genomic_end_ = end; }

        // Длина в координатах целевой последовательности
        int lengthInT() const;

        // Маска занятых позиций
        Eigen::VectorXi maskWhereOccupied() const;

        // Методы для работы с кандидатами
        const std::string &getDesignated() const { return designated_; }
        const std::vector<std::string> &getCandidates() const { return candidates_; }
        const std::vector<std::string> &getAlternativeCandidates() const { return alternative_candidates_; }
        const std::vector<std::string> &getGoodAlternativeCandidates() const { return good_alternative_candidates_; }

        void setGoodAlternativeCandidates(const std::vector<std::string> &good_list);
        void setGoodAlternativeCandidatesFromMultipleLists(const std::vector<std::vector<std::string>> &multiple_lists);

        // Методы для работы с вероятностями
        Eigen::Ref<const Eigen::VectorXd> likelihoodValuesRef(const std::optional<std::string>& candidate = std::nullopt) const;
        /**
         * @brief Возвращает сырой указатель на данные (для максимальной производительности)
         */
        const double *likelihoodData(const std::optional<std::string> &candidate = std::nullopt) const;
        /**
         * @brief Создаёт Map для подвектора (без копирования)
         */
        Eigen::Map<const Eigen::VectorXd> likelihoodSegment(int start, int size, const std::optional<std::string> &candidate = std::nullopt) const;

        double candidateMaxLikelihood(const std::optional<std::string> &candidate = std::nullopt) const;
        int candidateMaxLikelihoodPosT(const std::optional<std::string> &candidate = std::nullopt,
                                       bool include_master_region = false) const;
        double candidateLikelihoodAtDirEnd(const std::optional<std::string> &alternative_candidate = std::nullopt) const;

        // Расстояние позиций максимального правдоподобия
        int candidateMaxLikelihoodPosTDistanceToDesignated(const std::string &candidate,
                                                           bool include_master_region = false) const;

        // Фильтрация кандидатов
        std::vector<std::string> alternativeCandidatesWithMaxLikelihoodPosTDistanceBelow(int threshold_value) const;

        // Методы для работы с p-value
        double candidateAIC(const std::string &alternative_candidate) const;
        double candidatePValue(const std::string &alternative_candidate) const;
        std::vector<std::string> alternativeCandidatesWithPValueAbove(double threshold_value) const;

        // Филогенетическая фильтрация (требует CandidatesHierarchy)
        void saveAlternativeCandidatesInSameBranch(CandidatesHierarchy *lineage_hierarchy);
        std::vector<std::string> alternativeCandidatesInSameBranch(CandidatesHierarchy *lineage_hierarchy = nullptr);

        void saveAlternativeCandidatesInSameTree(CandidatesHierarchy *lineage_hierarchy);
        std::vector<std::string> alternativeCandidatesInSameTree(CandidatesHierarchy *lineage_hierarchy = nullptr);

        // Управление мастер-регионом
        void setMasterRegion(const Region *region);

        /**
         * @brief Возвращает мастер-регион для данного региона.
         *
         * Мастер-регион - это регион, которому данный регион подчиняется в модели 2BP.
         * Например, для L1_5' и L1_3' мастер-регионом является L1 (первый найденный).
         *
         * @return Константный указатель на мастер-регион, или this если мастер не установлен.
         *
         * @note Возвращаемый указатель действителен в течение времени жизни данного объекта.
         */
        const Region *getMasterRegion() const;

        /**
         * @brief Неконстантная версия getMasterRegion().
         *
         * Используйте с осторожностью, т.к. модификация мастер-региона может нарушить
         * инварианты других регионов, ссылающихся на него.
         *
         * @return Указатель на мастер-регион, или this если мастер не установлен.
         */
        Region *getMasterRegion();

        // Направление поиска
        int getSearchDir() const { return search_dir_; }
        void setSearchDir(int dir) { search_dir_ = dir; }

        // Статистика кандидатов
        const std::unordered_map<std::string, std::tuple<double, double, double>> &
        getCandidatesSimilarityStats() const { return candidates_similarity_stats_; }

        void setCandidatesSimilarityStats(
            const std::unordered_map<std::string, std::tuple<double, double, double>> &stats)
        {
            candidates_similarity_stats_ = stats;
        }

        // Вспомогательные методы
        std::string describe() const;
        std::string toString() const;

        // Статический метод конвертации позиции
        static int convertPosToT(int pos_start, const Eigen::VectorXd &seq_change);

    private:
        NamedMatrixPtr merged_df;

        // Данные региона
        int pos_start_;     // левая граница включительно
        int pos_end_;       // правая граница исключительно
        int t_pos_start_;   // левая граница в координатах t включительно
        int t_pos_end_;     // правая граница в координатах t исключительно
        int genomic_start_; // левая граница в геномных координатах включительно
        int genomic_end_;   // правая граница в геномных координатах исключительно

        // Кандидаты
        std::string designated_;
        std::vector<std::string> candidates_;
        std::vector<std::string> alternative_candidates_;
        std::vector<std::string> good_alternative_candidates_;

        // Вероятности
        Eigen::MatrixXd logp_values_; // num_genome_positions x num_candidates
        std::vector<double> max_likelihood_value_;
        std::vector<int> pos_max_;   // позиции в merged_df координатах
        std::vector<int> pos_max_t_; // позиции в координатах t

        // Статистика кандидатов: {candidate -> {likelihood, aic, p_value}}
        std::unordered_map<std::string, std::tuple<double, double, double>> candidates_similarity_stats_;

        // Филогенетическая фильтрация
        std::optional<std::vector<std::string>> alternative_candidates_in_same_branch_;
        std::optional<std::vector<std::string>> alternative_candidates_in_same_tree_;

        // Направление поиска (0 = вправо, 1 = влево)
        int search_dir_;

        // Мастер-регион (для зависимых регионов)
        const Region *master_region_;

        // Вспомогательные методы
        int indexOfCandidate(const std::optional<std::string> &alternative_candidate = std::nullopt) const;
        void checkIsValidCandidate(const std::optional<std::string> &candidate) const;
        void updateTPosStart();
        void updateTPosEnd();
        void updateGenomicStart();
        void updateGenomicEnd();
    };

} // namespace recombinhunt

#endif // RECOMBINHUNT_REGION_H