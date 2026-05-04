#ifndef RECOMBINHUNT_UTILS_H
#define RECOMBINHUNT_UTILS_H

#include "recombinhunt/types.hpp"
#include "recombinhunt/region.hpp"
#include "recombinhunt/genome_view.hpp"
#include "recombinhunt/environment.hpp"
#include <string>
#include <vector>
#include <tuple>
#include <unordered_map>
#include <Eigen/Dense>

namespace recombinhunt
{

    class Region;
    class GenomeView;
    class LineageHierarchy;

    // Порог для отношений вероятностей (используется в logp4all, logp4lin, clogp4all, clogp4lin)
    constexpr double RATIO_LOG_THRESHOLD = 0.001;
    constexpr double RATIO_MINUS_INF = -10.0;

    // Порог для абсолютных вероятностей (используется в log_values_pc, log_values_pc2l)
    constexpr double PROB_LOG_THRESHOLD = 1e-09;
    constexpr double PROB_MINUS_INF = -20.0;

    /**
     * Вычисляет логарифмы отношений правдоподобия для всех линий.
     */
    Eigen::MatrixXd logp4all(
        const NamedMatrix &p_merged_df,
        const Eigen::VectorXd &change_probabilities,
        Cache &cache);

    /**
     * Вычисляет логарифмы отношений правдоподобия для конкретной линии.
     */
    Eigen::VectorXd logp4lin(
        const std::string &l,
        const NamedMatrix &p_merged_df,
        const Eigen::VectorXd &change_probabilities,
        Cache &cache);

    /**
     * Вычисляет кумулятивные суммы логарифмов отношений для всех линий.
     */
    Eigen::MatrixXd clogp4all(
        const NamedMatrix &merged_df,
        const NamedMatrix &p_merged_df,
        const Eigen::VectorXd &change_probabilities,
        bool left_to_right,
        Cache &cache);

    /**
     * Вычисляет кумулятивные суммы логарифмов отношений для конкретной линии.
     */
    Eigen::VectorXd clogp4lin(
        const std::string &l,
        const NamedMatrix &merged_df,
        const Eigen::VectorXd &logp4l,
        bool left_to_right);

    /**
     * Находит топ-10 кандидатов в заданной области.
     */
    CandidatesResult top_candidates(
        const NamedMatrix &merged_df,
        const NamedMatrix &p_merged_df,
        const Eigen::VectorXd &change_probabilities,
        int l_edge_pos_idx,
        int r_edge_pos_idx,
        bool left_to_right,
        Cache &cache,
        const std::string &force_include_lineage = "",
        int min_target_len = 0);

    /**
     * Ищет лучший кандидат в области (двунаправленный поиск).
     */
    CandidatesResultWithDir search_L(
        const NamedMatrix &merged_df,
        const NamedMatrix &p_merged_df,
        const Eigen::VectorXd &change_probabilities,
        int l_edge_pos_idx,
        int r_edge_pos_idx,
        int min_target_len,
        Cache &cache);

    /**
     * Ищет лучший кандидат в фиксированном направлении.
     */
    CandidatesResult search_L_fixed_direction(
        const NamedMatrix &merged_df,
        const NamedMatrix &p_merged_df,
        const Eigen::VectorXd &change_probabilities,
        bool left_to_right,
        int l_edge_pos_idx,
        int r_edge_pos_idx,
        int min_target_len,
        Cache &cache);

    /**
     * Находит парный регион (для 2BP модели)
     */
    Region find_dual_region(
        const NamedMatrix &merged_df,
        const NamedMatrix &p_merged_df,
        const Eigen::VectorXd &change_probabilities,
        const Region &L1_reg,
        int l_edge,
        int r_edge,
        Cache &cache);

    /**
     * Вычисляет регион для конкретного кандидата
     */
    Region compute_region_for_candidate(
        const std::string &l,
        const NamedMatrix &merged_df,
        const NamedMatrix &p_merged_df,
        const Eigen::VectorXd &change_probabilities,
        int l_edge_pos_idx,
        int r_edge_pos_idx,
        bool left_to_right,
        Cache &cache);

    /**
     * Заполняет разрыв между двумя регионами
     */
    void fill_gap(
        const NamedMatrix &merged_df,
        const NamedMatrix &p_merged_df,
        const Eigen::VectorXd &change_probabilities,
        Region &left_region,
        Region &right_region);

    /**
     * Вычисляет AIC для диапазона (используется для сравнения 1BP и 2BP моделей)
     */
    double aic_on_range(
        const NamedMatrix &merged_df,
        const NamedMatrix &p_merged_df,
        const Eigen::VectorXd &change_probabilities,
        const std::vector<Region> &regions,
        int l_edge_pos_idx,
        int r_edge_pos_idx,
        Cache &cache);

    /**
     * Вычисляет AIC и p-values для модели
     */
    std::pair<std::unordered_map<std::string, double>, std::unordered_map<std::string, double>> aik_p_values(
        const NamedMatrix &merged_df,
        const NamedMatrix &p_merged_df,
        const Eigen::VectorXd &change_probabilities,
        const std::vector<Region> &regions);

    /**
     * Обновляет p-values для всех регионов
     */
    void update_region_p_values(
        const NamedMatrix &merged_df,
        const NamedMatrix &p_merged_df,
        const Eigen::VectorXd &change_probabilities,
        std::vector<Region> &regions,
        Cache &cache);

    /**
     * Создает ключ для кэша
     */
    std::string makeCacheKey(const std::string &prefix, const std::vector<int> &shape, bool flag = false);

    /**
     * Вычисляет количество изменений целевой последовательности в диапазоне
     */
    int countTargetChanges(const NamedMatrix &merged_df, int start, int end);

    /**
     * Создает маску изменений для кандидатов региона
     */
    Eigen::VectorXi mask_changes_of_candidates_or_target(
        const NamedMatrix &merged_df,
        const Region &region);

    /**
     * Сравнивает два AIC значения и вычисляет p-value
     */
    double compare_aik(double v1, double v2);

    /**
     * Проверяет, находятся ли назначенные кандидаты в одной ветке иерархии
     */
    bool designated_candidates_in_same_hierarchy_branch(
        const GenomeView &gen,
        CandidatesHierarchy &lh);

    /**
     * Вычисляет логарифмические значения для целевой последовательности
     */
    Eigen::VectorXd log_values_pc(
        const NamedMatrix &merged_df,
        const Eigen::VectorXd &change_probabilities,
        const Eigen::VectorXi &change_mask,
        bool left_to_right = true);

    /**
     * Вычисляет логарифмические значения для линии
     */
    Eigen::VectorXd log_values_pc2l(
        const std::string &l,
        const NamedMatrix &merged_df,
        const NamedMatrix &p_merged_df,
        const Eigen::VectorXi &change_mask,
        bool left_to_right = true);

} // namespace recombinhunt

#endif // RECOMBINHUNT_UTILS_H