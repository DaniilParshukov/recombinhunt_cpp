#include "recombinhunt/utils.hpp"
#include "recombinhunt/region.hpp"
#include "recombinhunt/genome_view.hpp"
#include "recombinhunt/environment.hpp"
#include <cmath>
#include <iostream>
#include <algorithm>
#include <sstream>
#include <stdexcept>
#include <iostream>
#include <limits>

namespace recombinhunt
{

    std::string makeCacheKey(const std::string &prefix, const std::vector<int> &shape, bool flag)
    {
        std::stringstream ss;
        ss << prefix << "_";
        for (size_t i = 0; i < shape.size(); ++i)
        {
            if (i > 0)
                ss << "x";
            ss << shape[i];
        }
        if (flag)
            ss << "_" << (flag ? "R" : "L");
        return ss.str();
    }

    int countTargetChanges(const NamedMatrix &merged_df, int start, int end)
    {
        const auto &seq_change = merged_df.getSeqChange();

        start = std::max(0, start);
        end = std::min(static_cast<int>(seq_change.size()), end);

        if (start >= end)
        {
            return 0;
        }

        int count = 0;
        for (int i = start; i < end; ++i)
        {
            if (seq_change(i) > 0.5)
                count++;
        }
        return count;
    }

    Eigen::MatrixXd logp4all(
        const NamedMatrix &p_merged_df,
        const Eigen::VectorXd &change_probabilities,
        Cache &cache)
    {

        // Создаём ключ для кэша
        std::vector<int> shape = {static_cast<int>(p_merged_df.data.rows()),
                                  static_cast<int>(p_merged_df.data.cols())};
        std::string key = makeCacheKey("logp4all", shape, false);

        // Проверяем кэш
        auto cached = cache.getMatrix(key);
        if (cached)
        {
            return *cached;
        }

        int n_positions = p_merged_df.data.rows();
        int n_lineages = p_merged_df.getNumLineages();

        // Получаем данные линий (без колонок merg_pos и seq_change)
        auto lineage_data = p_merged_df.lineageData();

        // Вычисляем p_ratio = lineage_data / change_probabilities
        Eigen::MatrixXd p_ratio(n_positions, n_lineages);

        for (int j = 0; j < n_lineages; ++j)
        {
            for (int i = 0; i < n_positions; ++i)
            {
                double cp = change_probabilities(i);
                double c2lp = lineage_data(i, j);

                if (cp != 0.0)
                {
                    p_ratio(i, j) = c2lp / cp;
                }
                else
                {
                    p_ratio(i, j) = 1.0;
                }
            }
        }

        // Применяем пороги и вычисляем логарифм
        Eigen::MatrixXd logp(n_positions, n_lineages);

        for (int j = 0; j < n_lineages; ++j)
        {
            for (int i = 0; i < n_positions; ++i)
            {
                double ratio = p_ratio(i, j);

                if (ratio > RATIO_LOG_THRESHOLD)
                {
                    logp(i, j) = std::log(ratio);
                }
                else
                {
                    logp(i, j) = RATIO_MINUS_INF;
                }
            }
        }

        // Сохраняем в кэш
        cache.storeMatrix(key, logp);

        return logp;
    }

    Eigen::VectorXd logp4lin(
        const std::string &l,
        const NamedMatrix &p_merged_df,
        const Eigen::VectorXd &change_probabilities,
        Cache &cache)
    {

        // Пробуем получить из кэша logp4all
        std::vector<int> shape = {static_cast<int>(p_merged_df.data.rows()),
                                  static_cast<int>(p_merged_df.data.cols())};
        std::string key = makeCacheKey("logp4all", shape, false);

        auto cached_all = cache.getMatrix(key);
        if (cached_all)
        {
            // Берём нужную колонку из закэшированной матрицы
            int col_idx = p_merged_df.getColIndex(l);
            if (col_idx >= 0 && col_idx < cached_all->cols())
            {
                return cached_all->col(col_idx);
            }
        }

        // Если нет в кэше - вычисляем для конкретной линии
        int n_positions = p_merged_df.data.rows();
        int col_idx = p_merged_df.getColIndex(l);

        if (col_idx < 0 || !p_merged_df.isLineageColumn(col_idx))
        {
            throw std::runtime_error("Lineage " + l + " not found in p_merged_df");
        }

        auto lineage_data = p_merged_df.lineageData();
        Eigen::VectorXd logp4l(n_positions);

        for (int i = 0; i < n_positions; ++i)
        {
            double cp = change_probabilities(i);
            double c2lp = lineage_data(i, col_idx);

            double ratio;
            if (cp == 0.0)
            {
                ratio = 1.0;
            }
            else
            {
                ratio = c2lp / cp;
            }

            if (ratio > RATIO_LOG_THRESHOLD)
            {
                logp4l(i) = std::log(ratio);
            }
            else
            {
                logp4l(i) = RATIO_MINUS_INF;
            }
        }

        return logp4l;
    }

    Eigen::MatrixXd clogp4all(
        const NamedMatrix &merged_df,
        const NamedMatrix &p_merged_df,
        const Eigen::VectorXd &change_probabilities,
        bool left_to_right,
        Cache &cache)
    {

        // Создаём ключ для кэша
        std::vector<int> shape = {static_cast<int>(merged_df.data.rows()), static_cast<int>(merged_df.data.cols())};
        std::string key = makeCacheKey("clogp4all", shape, left_to_right);

        // Проверяем кэш
        auto cached = cache.getMatrix(key);
        if (cached)
        {
            return *cached;
        }

        // Получаем логарифмы отношений для всех линий
        Eigen::MatrixXd logp = logp4all(p_merged_df, change_probabilities, cache);

        int n_positions = merged_df.data.rows();
        int n_lineages = p_merged_df.getNumLineages();

        // Получаем изменения целевой последовательности
        const auto &changes_of_target = merged_df.getSeqChange();

        // Получаем данные линий (без метаданных)
        auto lineage_data = merged_df.lineageData();

        // Вычисляем матрицу вкладов (n_positions × n_lineages)
        Eigen::MatrixXd contribs(n_positions, n_lineages);

        for (int j = 0; j < n_lineages; ++j)
        {
            for (int i = 0; i < n_positions; ++i)
            {
                double logp_val = logp(i, j);

                if (changes_of_target(i) > 0.5)
                {
                    contribs(i, j) = logp_val;
                }
                else if (lineage_data(i, j) > 0.5)
                {
                    contribs(i, j) = -logp_val;
                }
                else
                {
                    contribs(i, j) = 0.0;
                }
            }
        }

        // Кумулятивная сумма в правильном направлении
        Eigen::MatrixXd result(n_positions, n_lineages);

        if (left_to_right)
        {
            for (int j = 0; j < n_lineages; ++j)
            {
                double cumulative = 0.0;
                for (int i = 0; i < n_positions; ++i)
                {
                    cumulative += contribs(i, j);
                    result(i, j) = cumulative;
                }
            }
        }
        else
        {
            Eigen::MatrixXd reversed_contribs = contribs.colwise().reverse().eval();

            Eigen::MatrixXd cumsum_reversed(n_positions, n_lineages);
            for (int j = 0; j < n_lineages; ++j)
            {
                double cumulative = 0.0;
                for (int i = 0; i < n_positions; ++i)
                {
                    cumulative += reversed_contribs(i, j);
                    cumsum_reversed(i, j) = cumulative;
                }
            }

            result = cumsum_reversed.colwise().reverse().eval();
        }

        cache.storeMatrix(key, result);

        return result;
    }

    Eigen::VectorXd clogp4lin(
        const std::string &l,
        const NamedMatrix &merged_df,
        const Eigen::VectorXd &logp4l,
        bool left_to_right)
    {

        int n_positions = merged_df.data.rows();

        const auto &changes_of_target = merged_df.getSeqChange();

        int col_idx = merged_df.getColIndex(l);
        if (col_idx < 0 || !merged_df.isLineageColumn(col_idx))
        {
            throw std::runtime_error("Lineage " + l + " not found in merged_df lineage columns");
        }

        auto lineage_data = merged_df.lineageData();

        // Вычисляем вектор вкладов
        Eigen::VectorXd contribs(n_positions);
        for (int i = 0; i < n_positions; ++i)
        {
            double logp_val = logp4l(i);

            if (changes_of_target(i) > 0.5)
            {
                contribs(i) = logp_val;
            }
            else if (lineage_data(i, col_idx) > 0.5)
            {
                contribs(i) = -logp_val;
            }
            else
            {
                contribs(i) = 0.0;
            }
        }

        // Кумулятивная сумма в правильном направлении
        Eigen::VectorXd result(n_positions);

        if (left_to_right)
        {
            double cumulative = 0.0;
            for (int i = 0; i < n_positions; ++i)
            {
                cumulative += contribs(i);
                result(i) = cumulative;
            }
        }
        else
        {
            Eigen::VectorXd reversed_contribs = contribs.reverse().eval();

            Eigen::VectorXd cumsum_reversed(n_positions);
            double cumulative = 0.0;
            for (int i = 0; i < n_positions; ++i)
            {
                cumulative += reversed_contribs(i);
                cumsum_reversed(i) = cumulative;
            }

            result = cumsum_reversed.reverse().eval();
        }

        return result;
    }

    double compare_aik(double v1, double v2)
    {
        double diff = v1 - v2;
        try
        {
            return std::exp(diff / 2.0);
        }
        catch (const std::overflow_error &)
        {
            if (diff < 0)
            {
                return -std::numeric_limits<double>::infinity();
            }
            else
            {
                return std::numeric_limits<double>::infinity();
            }
        }
    }

    Eigen::VectorXi mask_changes_of_candidates_or_target(
        const NamedMatrix &merged_df,
        const Region &region)
    {

        int n_positions = merged_df.data.rows();
        Eigen::VectorXi candidates_change_mask = Eigen::VectorXi::Zero(n_positions);

        // Маска для всех кандидатов региона
        for (const auto &c : region.getCandidates())
        {
            int col_idx = merged_df.getColIndex(c);
            if (col_idx >= 0)
            {
                candidates_change_mask = candidates_change_mask.array() ||
                                         merged_df.data.col(col_idx).cast<int>().array();
            }
        }

        // Добавляем изменения целевой последовательности
        const auto &seq_change = merged_df.getSeqChange();
        for (int i = 0; i < n_positions; ++i)
        {
            if (seq_change(i) > 0.5)
            {
                candidates_change_mask(i) = 1;
            }
        }

        // Обрезаем по границам региона
        int pos_start = region.getPosStart();
        int pos_end = region.getPosEnd();
        if (pos_start > 0)
        {
            candidates_change_mask.head(pos_start).setZero();
        }
        if (pos_end < n_positions)
        {
            candidates_change_mask.tail(n_positions - pos_end).setZero();
        }

        return candidates_change_mask;
    }

    CandidatesResult top_candidates(
        const NamedMatrix &merged_df,
        const NamedMatrix &p_merged_df,
        const Eigen::VectorXd &change_probabilities,
        int l_edge_pos_idx,
        int r_edge_pos_idx,
        bool left_to_right,
        Cache &cache,
        const std::string &force_include_lineage,
        int min_target_len)
    {

        const int n_positions = merged_df.data.rows();
        const int n_lineages = p_merged_df.getNumLineages();

        if (l_edge_pos_idx < 0 || r_edge_pos_idx > n_positions || l_edge_pos_idx >= r_edge_pos_idx)
        {
            throw std::runtime_error("Invalid region boundaries in top_candidates");
        }

        Eigen::MatrixXd all_likelihoods = clogp4all(merged_df, p_merged_df,
                                                    change_probabilities,
                                                    left_to_right, cache);

        int window_size = r_edge_pos_idx - l_edge_pos_idx;
        Eigen::MatrixXd all_likelihoods_window = all_likelihoods.block(
            l_edge_pos_idx, 0, window_size, n_lineages);

        // Сдвигаем значения
        if ((left_to_right && l_edge_pos_idx > 0) || (!left_to_right && r_edge_pos_idx < n_positions))
        {
            int shift_pos_idx = left_to_right ? (l_edge_pos_idx - 1) : std::min(r_edge_pos_idx, n_positions - 1);
            Eigen::VectorXd shift_values = all_likelihoods.row(shift_pos_idx).head(n_lineages);
            all_likelihoods_window = all_likelihoods_window.rowwise() - shift_values.transpose();
        }

        // Находим максимумы
        Eigen::VectorXd max4lin = all_likelihoods_window.colwise().maxCoeff();

        // Находим позиции максимумов
        std::vector<int> pos_max4lin(n_lineages);
        for (int j = 0; j < n_lineages; ++j)
        {
            double max_val = max4lin(j);
            int max_pos = -1;
            for (int i = 0; i < window_size; ++i)
            {
                if (std::abs(all_likelihoods_window(i, j) - max_val) < 1e-10)
                {
                    max_pos = i;
                    if (left_to_right)
                        break; // берём первое вхождение для left_to_right
                }
            }
            pos_max4lin[j] = max_pos + l_edge_pos_idx;
        }

        // Фильтруем по минимальному количеству изменений
        std::vector<int> valid_indices;
        for (int j = 0; j < n_lineages; ++j)
        {
            int changes_count;
            if (left_to_right)
            {
                changes_count = countTargetChanges(merged_df, l_edge_pos_idx, pos_max4lin[j] + 1);
            }
            else
            {
                changes_count = countTargetChanges(merged_df, pos_max4lin[j], r_edge_pos_idx);
            }

            if (changes_count >= min_target_len)
            {
                valid_indices.push_back(j);
            }
        }

        if (valid_indices.empty())
        {
            if (valid_indices.empty()) {
                valid_indices.resize(n_lineages);
                std::iota(valid_indices.begin(), valid_indices.end(), 0);
                
                std::sort(valid_indices.begin(), valid_indices.end(),
                        [&max4lin](int a, int b) { return max4lin(a) > max4lin(b); });
            }
        }

        // Сортируем по убыванию максимумов
        std::sort(valid_indices.begin(), valid_indices.end(),
                  [&max4lin](int a, int b)
                  { return max4lin(a) > max4lin(b); });

        // Выбираем топ-10
        int top_n = std::min(10, static_cast<int>(valid_indices.size()));
        std::vector<int> top_indices(valid_indices.begin(), valid_indices.begin() + top_n);

        // Проверяем линии с одинаковым максимумом
        double top_max = max4lin(top_indices[0]);
        std::vector<int> equal_max_indices;
        for (int idx : top_indices)
        {
            if (std::abs(max4lin(idx) - top_max) < 1e-10)
            {
                equal_max_indices.push_back(idx);
            }
            else
            {
                break;
            }
        }

        if (equal_max_indices.size() > 10)
        {
            top_indices = equal_max_indices;
        }

        // Принудительно включаем указанную линию
        if (!force_include_lineage.empty())
        {
            int forced_idx = p_merged_df.getColIndex(force_include_lineage);
            if (forced_idx >= 0 && forced_idx < n_lineages)
            {
                if (std::find(top_indices.begin(), top_indices.end(), forced_idx) == top_indices.end())
                {
                    top_indices.push_back(forced_idx);
                }
            }
        }

        std::vector<std::string> names_top_lin;
        names_top_lin.reserve(top_indices.size());
        for (int idx : top_indices)
        {
            names_top_lin.push_back(p_merged_df.col_names[idx]);
        }

        // Формируем векторы результатов
        Eigen::VectorXd max_top_lin(top_indices.size());
        std::vector<int> pos_max_top_lin(top_indices.size());

        for (size_t i = 0; i < top_indices.size(); ++i)
        {
            int idx = top_indices[i];
            max_top_lin(i) = max4lin(idx);
            pos_max_top_lin[i] = pos_max4lin[idx];
        }

        // Матрица вероятностей для топ-кандидатов
        Eigen::MatrixXd likelihoods_top(n_positions, top_indices.size());
        for (size_t i = 0; i < top_indices.size(); ++i)
        {
            likelihoods_top.col(i) = all_likelihoods.col(top_indices[i]);
        }

        return std::make_tuple(names_top_lin, max_top_lin, pos_max_top_lin, likelihoods_top);
    }

    CandidatesResultWithDir search_L(
        const NamedMatrix &merged_df,
        const NamedMatrix &p_merged_df,
        const Eigen::VectorXd &change_probabilities,
        int l_edge_pos_idx,
        int r_edge_pos_idx,
        int min_target_len,
        Cache &cache)
    {

        // Результаты для обоих направлений
        std::optional<CandidatesResult> candidates2dx;
        std::optional<CandidatesResult> candidates2sx;

        // Поиск вправо (direction = 0)
        try
        {
            candidates2dx = top_candidates(merged_df, p_merged_df, change_probabilities,
                                           l_edge_pos_idx, r_edge_pos_idx, true, cache,
                                           "", min_target_len);
        }
        catch (const std::runtime_error &)
        {
            // Нет кандидатов в правом направлении
        }

        // Поиск влево (direction = 1)
        try
        {
            candidates2sx = top_candidates(merged_df, p_merged_df, change_probabilities,
                                           l_edge_pos_idx, r_edge_pos_idx, false, cache,
                                           "", min_target_len);
        }
        catch (const std::runtime_error &)
        {
            // Нет кандидатов в левом направлении
        }

        int direction = 0;

        if (candidates2dx.has_value() && candidates2sx.has_value())
        {
            // Сравниваем максимальные значения
            double max_dx = std::get<1>(*candidates2dx)(0);
            double max_sx = std::get<1>(*candidates2sx)(0);
            direction = (max_dx < max_sx) ? 1 : 0;
        }
        else if (candidates2dx.has_value())
        {
            direction = 0;
        }
        else if (candidates2sx.has_value())
        {
            direction = 1;
        }
        else
        {
            throw std::runtime_error("No candidates found searching in both directions");
        }

        // Возвращаем результат с направлением
        const auto &result = (direction == 0) ? *candidates2dx : *candidates2sx;
        return std::tuple_cat(result, std::make_tuple(direction));
    }

    CandidatesResult search_L_fixed_direction(
        const NamedMatrix &merged_df,
        const NamedMatrix &p_merged_df,
        const Eigen::VectorXd &change_probabilities,
        bool left_to_right,
        int l_edge_pos_idx,
        int r_edge_pos_idx,
        int min_target_len,
        Cache &cache)
    {

        return top_candidates(merged_df, p_merged_df, change_probabilities,
                              l_edge_pos_idx, r_edge_pos_idx, left_to_right, cache,
                              "", min_target_len);
    }

    Region compute_region_for_candidate(
        const std::string &l,
        const NamedMatrix &merged_df,
        const NamedMatrix &p_merged_df,
        const Eigen::VectorXd &change_probabilities,
        int l_edge_pos_idx,
        int r_edge_pos_idx,
        bool left_to_right,
        Cache &cache)
    {

        // Получаем логарифмы отношений для линии
        Eigen::VectorXd logp4l = logp4lin(l, p_merged_df, change_probabilities, cache);

        // Получаем кумулятивную сумму
        Eigen::VectorXd cl = clogp4lin(l, merged_df, logp4l, left_to_right);

        int window_size = r_edge_pos_idx - l_edge_pos_idx;

        // Проверка границ
        if (l_edge_pos_idx < 0 || r_edge_pos_idx > static_cast<int>(cl.size()) || window_size <= 0)
        {
            throw std::runtime_error("Invalid region boundaries in compute_region_for_candidate");
        }

        Eigen::VectorXd cl_window = cl.segment(l_edge_pos_idx, window_size);

        // Находим максимум в окне
        double max_l = cl_window.maxCoeff();

        // Находим позицию максимума
        int max_l_pos_idx = -1;

        if (left_to_right)
        {
            for (int i = 0; i < window_size; ++i)
            {
                if (std::abs(cl_window(i) - max_l) < 1e-10)
                {
                    max_l_pos_idx = i;
                    break;
                }
            }
        }
        else
        {
            for (int i = window_size - 1; i >= 0; --i)
            {
                if (std::abs(cl_window(i) - max_l) < 1e-10)
                {
                    max_l_pos_idx = i;
                    break;
                }
            }
        }

        if (max_l_pos_idx == -1)
        {
            throw std::runtime_error("No maximum found in cl_window for candidate " + l);
        }

        max_l_pos_idx += l_edge_pos_idx;
        int direction = left_to_right ? 0 : 1;

        return Region::fromSingleCandidate(l, max_l, max_l_pos_idx, cl, direction,
                                           std::make_shared<NamedMatrix>(merged_df), l_edge_pos_idx, r_edge_pos_idx);
    }

    Region find_dual_region(
        const NamedMatrix &merged_df,
        const NamedMatrix &p_merged_df,
        const Eigen::VectorXd &change_probabilities,
        const Region &L1_reg,
        int l_edge,
        int r_edge,
        Cache &cache)
    {

        int new_direction = 1 - L1_reg.getSearchDir();
        bool left_to_right = (new_direction == 0);

        Region new_region = compute_region_for_candidate(
            L1_reg.getDesignated(), merged_df, p_merged_df, change_probabilities,
            l_edge, r_edge, left_to_right, cache);

        new_region.setMasterRegion(&L1_reg);

        return new_region;
    }

    void fill_gap(
        const NamedMatrix &merged_df,
        const NamedMatrix &p_merged_df,
        const Eigen::VectorXd &change_probabilities,
        Region &left_region,
        Region &right_region)
    {

        const int l_gap_edge = left_region.getPosEnd();
        const int r_gap_edge = right_region.getPosStart();

        if (l_gap_edge >= r_gap_edge)
            return;

        // Получаем данные через указатели
        const double *logp4L_SX_data = left_region.likelihoodData(left_region.getDesignated());
        const double *logp4L_DX_data = right_region.likelihoodData(right_region.getDesignated());

        const auto &seq_change = merged_df.getSeqChange();

        double max_sum = -std::numeric_limits<double>::infinity();
        int max_pos_idx = 0;
        bool found_valid = false;

        for (int i = l_gap_edge; i < r_gap_edge; ++i)
        {
            if (seq_change(i) <= 0.5)
            {
                double sum_val = logp4L_SX_data[i] + logp4L_DX_data[i];
                if (sum_val > max_sum)
                {
                    max_sum = sum_val;
                    max_pos_idx = i - l_gap_edge;
                    found_valid = true;
                }
            }
        }

        if (!found_valid)
        {
            max_sum = -std::numeric_limits<double>::infinity();
            for (int i = l_gap_edge; i < r_gap_edge; ++i)
            {
                double sum_val = logp4L_SX_data[i] + logp4L_DX_data[i];
                if (sum_val > max_sum)
                {
                    max_sum = sum_val;
                    max_pos_idx = i - l_gap_edge;
                }
            }
        }

        const int new_boundary = l_gap_edge + max_pos_idx;
        left_region.setPosEnd(new_boundary);
        right_region.setPosStart(new_boundary);
    }

    double aic_on_range(
        const NamedMatrix &merged_df,
        const NamedMatrix &p_merged_df,
        const Eigen::VectorXd &change_probabilities,
        const std::vector<Region> &regions,
        int l_edge_pos_idx,
        int r_edge_pos_idx,
        Cache &cache)
    {

        if (regions.empty())
        {
            throw std::invalid_argument("regions list is empty");
        }

        int n_positions = merged_df.data.rows();

        std::vector<const Region *> interested_regions;
        for (const auto &r : regions)
        {
            if (!(r.getPosEnd() <= l_edge_pos_idx || r.getPosStart() >= r_edge_pos_idx))
            {
                interested_regions.push_back(&r);
            }
        }

        if (interested_regions.empty())
        {
            throw std::invalid_argument("No regions intersect the given range");
        }

        std::vector<std::string> interested_candidates;
        for (const auto &r : interested_regions)
        {
            interested_candidates.push_back(r->getDesignated());
        }

        Eigen::VectorXi candidates_change_mask = Eigen::VectorXi::Zero(n_positions);
        for (const auto &c : interested_candidates)
        {
            int col_idx = merged_df.getColIndex(c);
            if (col_idx >= 0)
            {
                candidates_change_mask = candidates_change_mask.array() ||
                                         merged_df.data.col(col_idx).cast<int>().array();
            }
        }

        const auto &seq_change = merged_df.getSeqChange();
        for (int i = 0; i < n_positions; ++i)
        {
            if (seq_change(i) > 0.5)
            {
                candidates_change_mask(i) = 1;
            }
        }

        candidates_change_mask.head(l_edge_pos_idx).setZero();
        candidates_change_mask.tail(n_positions - r_edge_pos_idx).setZero();

        int n_parameters = candidates_change_mask.sum();

        double sum_clog = 0.0;

        for (size_t i = 0; i < interested_regions.size(); ++i)
        {
            const auto &r = interested_regions[i];
            const auto &c = interested_candidates[i];

            int s = std::max(r->getPosStart(), l_edge_pos_idx);
            int e = std::min(r->getPosEnd(), r_edge_pos_idx);

            if (s >= e)
                continue;

            Eigen::VectorXd logp4l = logp4lin(c, p_merged_df, change_probabilities, cache);

            int col_idx = merged_df.getColIndex(c);
            if (col_idx < 0)
            {
                throw std::runtime_error("Lineage " + c + " not found in merged_df");
            }

            double cumulative = 0.0;
            for (int pos = s; pos < e; ++pos)
            {
                double logp_val = logp4l(pos);

                if (seq_change(pos))
                {
                    cumulative += logp_val;
                }
                else
                {
                    if (merged_df.data(pos, col_idx) > 0.5)
                    {
                        cumulative -= logp_val;
                    }
                }
            }

            sum_clog += cumulative;
        }

        int n_regions = interested_regions.size();
        double aic = 2.0 * (n_parameters + n_regions - 1) - 2.0 * sum_clog;

        return aic;
    }

    /**
     * Логическое OR между двумя целочисленными векторами-масками
     * Использует Eigen::Array для векторизованных операций без копирования
     */
    inline Eigen::VectorXi mask_or(const Eigen::VectorXi &a, const Eigen::VectorXi &b)
    {
        return (a.array() || b.array()).cast<int>();
    }

    /**
     * Логическое OR между целочисленной маской и вещественным вектором
     * Автоматически преобразует double > 0.5 в bool
     */
    inline Eigen::VectorXi mask_or(const Eigen::VectorXi &a, const Eigen::VectorXd &b)
    {
        return (a.cast<bool>().array() || (b.array() > 0.5)).cast<int>();
    }

    /**
     * Логическое OR между целочисленной маской и блоком матрицы
     */
    inline Eigen::VectorXi mask_or(const Eigen::VectorXi &a, const Eigen::VectorBlock<Eigen::VectorXd> &b)
    {
        return (a.cast<bool>().array() || (b.array() > 0.5)).cast<int>();
    }

    /**
     * Построение объединённой маски мутаций для списка кандидатов и целевой последовательности
     */
    inline Eigen::VectorXi build_union_mask(
        const NamedMatrix &merged_df,
        const std::vector<std::string> &candidates)
    {

        int n_positions = merged_df.data.rows();

        // Начинаем с нулевой маски
        Eigen::VectorXi mask = Eigen::VectorXi::Zero(n_positions);

        // Добавляем мутации всех кандидатов
        for (const auto &c : candidates)
        {
            int col_idx = merged_df.getColIndex(c);
            if (col_idx >= 0 && merged_df.isLineageColumn(col_idx))
            {
                mask = (mask.cast<bool>().array() || (merged_df.data.col(col_idx).array() > 0.5)).cast<int>();
            }
        }

        // Добавляем мутации целевой последовательности
        mask = (mask.cast<bool>().array() || (merged_df.getSeqChange().array() > 0.5)).cast<int>();

        return mask;
    }

    /**
     * Применение региональных границ к маске (обнуление вне региона)
     * Работает in-place для эффективности
     */
    inline void apply_region_bounds(
        Eigen::VectorXi &mask,
        int start_pos,
        int end_pos,
        int total_length)
    {

        // Обнуляем до start_pos
        if (start_pos > 0)
        {
            mask.head(start_pos).setZero();
        }

        // Обнуляем после end_pos
        if (end_pos < total_length)
        {
            mask.tail(total_length - end_pos).setZero();
        }
    }

    std::pair<std::unordered_map<std::string, double>,
              std::unordered_map<std::string, double>> aik_p_values(
        const NamedMatrix &merged_df,
        const NamedMatrix &p_merged_df,
        const Eigen::VectorXd &change_probabilities,
        const std::vector<Region> &regions)
    {

        // Шаг 0: Валидация входных данных
        if (regions.empty())
        {
            throw std::invalid_argument("aik_p_values: regions list is empty");
        }

        const int n_positions = merged_df.data.rows();

        // Шаг 1: Сбор кандидатов и их регионов
        std::vector<std::string> candidates;
        std::vector<std::pair<int, int>> candidates_regions;
        candidates.reserve(regions.size());
        candidates_regions.reserve(regions.size());

        for (const auto &r : regions)
        {
            candidates.push_back(r.getDesignated());
            candidates_regions.emplace_back(r.getPosStart(), r.getPosEnd());
        }

        // Уникальные кандидаты (для AIC одиночных моделей)
        std::unordered_set<std::string> unique_candidates(candidates.begin(), candidates.end());

        // Шаг 2: Построение объединённой маски параметров
        Eigen::VectorXi full_mask = build_union_mask(merged_df, candidates);

        const int n_parameters = full_mask.sum();

        if (n_parameters == 0)
        {
            throw std::runtime_error("aik_p_values: mask is empty - no parameters in model");
        }

        // Шаг 3: AIC для каждого уникального кандидата (single-lineage models)
        std::unordered_map<std::string, double> aik;

        for (const auto &c : unique_candidates)
        {
            // Вычисляем log-likelihood для кандидата на полной маске
            Eigen::VectorXd log_values = log_values_pc2l(
                c, merged_df, p_merged_df, full_mask, true);

            if (log_values.size() > 0)
            {
                const double c_log = log_values(log_values.size() - 1);
                aik[c] = 2.0 * n_parameters - 2.0 * c_log;
            }
            else
            {
                // Если нет активных позиций, AIC = бесконечность
                aik[c] = std::numeric_limits<double>::infinity();
                std::cerr << "Warning: Empty log_values for candidate " << c << std::endl;
            }
        }

        // Шаг 4: AIC для general_sc2_model (single-change model)
        Eigen::VectorXd log_values_sc2 = log_values_pc(
            merged_df, change_probabilities, full_mask, true);

        if (log_values_sc2.size() > 0)
        {
            const double c_log_sc2 = log_values_sc2(log_values_sc2.size() - 1);
            aik["general_sc2_model"] = 2.0 * n_parameters - 2.0 * c_log_sc2;
        }
        else
        {
            aik["general_sc2_model"] = std::numeric_limits<double>::infinity();
        }

        // Шаг 5: AIC для рекомбинантной модели (если больше одного уникального кандидата)
        if (unique_candidates.size() > 1)
        {
            double sum_clog = 0.0;

            for (size_t i = 0; i < candidates.size(); ++i)
            {
                const auto &c = candidates[i];
                const int s = candidates_regions[i].first;
                const int e = candidates_regions[i].second;

                // Копируем маску для модификации (необходимо для apply_region_bounds)
                Eigen::VectorXi region_mask = full_mask;

                // Обнуляем части маски вне региона
                apply_region_bounds(region_mask, s, e, n_positions);

                // Пропускаем если регион пустой
                if (region_mask.sum() == 0)
                {
                    continue;
                }

                // Вычисляем log-likelihood для кандидата в его регионе
                Eigen::VectorXd log_values_region = log_values_pc2l(
                    c, merged_df, p_merged_df, region_mask, true);

                if (log_values_region.size() > 0)
                {
                    sum_clog += log_values_region(log_values_region.size() - 1);
                }
            }

            // Рекомбинантная модель имеет на 1 параметр больше (точка разрыва)
            aik["recombinant_model"] = 2.0 * (n_parameters + 1) - 2.0 * sum_clog;
        }

        // Шаг 6: Вычисление p-values
        std::unordered_map<std::string, double> p_values;

        if (unique_candidates.size() > 1)
        {
            // Сравниваем рекомбинантную модель с каждой одиночной
            const double recombinant_aik = aik.at("recombinant_model");

            for (const auto &c : unique_candidates)
            {
                const std::string key = "recombinant_model vs " + c;
                p_values[key] = compare_aik(recombinant_aik, aik.at(c));
            }
        }
        else if (unique_candidates.size() == 1)
        {
            // Сравниваем одиночную модель с general_sc2_model
            const std::string &c = *unique_candidates.begin();
            const std::string key = c + " vs general_sc2_model";
            p_values[key] = compare_aik(aik.at(c), aik.at("general_sc2_model"));
        }

        return {aik, p_values};
    }

    void update_region_p_values(
        const NamedMatrix &merged_df,
        const NamedMatrix &p_merged_df,
        const Eigen::VectorXd &change_probabilities,
        std::vector<Region> &regions,
        Cache &cache)
    {
        
        for (size_t i = 0; i < regions.size(); ++i) {
            const auto& r = regions[i];
        }

        
        bool is_2bp = (regions.size() == 3);

        if (is_2bp)
        {
            Region &L1_5p = regions[0];
            Region &L2 = regions[1];
            Region &L1_3p = regions[2];

            // Объединяем L1_5p и L1_3p
            Eigen::VectorXi L1_changes = mask_changes_of_candidates_or_target(merged_df, L1_5p).array() ||
                                         mask_changes_of_candidates_or_target(merged_df, L1_3p).array();

            std::vector<std::string> all_other_candidates;
            for (const auto &c : L1_5p.getAlternativeCandidates())
            {
                all_other_candidates.push_back(c);
            }
            for (const auto &c : L1_3p.getAlternativeCandidates())
            {
                all_other_candidates.push_back(c);
            }

            std::vector<std::string> all_candidates = {L1_5p.getDesignated()};
            all_candidates.insert(all_candidates.end(), all_other_candidates.begin(),
                                  all_other_candidates.end());

            int n_parameters = L1_changes.sum();
            std::unordered_map<std::string, double> likelihood_candidates;
            std::unordered_map<std::string, double> aic_candidates;

            for (const auto &c : all_candidates)
            {
                Eigen::VectorXd logp4l = logp4lin(c, p_merged_df, change_probabilities, cache);
                std::vector<double> logp_masked;
                for (int i = 0; i < logp4l.size(); ++i)
                {
                    if (L1_changes(i))
                    {
                        logp_masked.push_back(logp4l(i));
                    }
                }

                Eigen::VectorXd logp4l_masked(logp_masked.size());
                for (size_t i = 0; i < logp_masked.size(); ++i)
                {
                    logp4l_masked(i) = logp_masked[i];
                }

                Eigen::VectorXd clog = clogp4lin(c, merged_df, logp4l_masked, true);
                if (clog.size() > 0)
                {
                    double c_log = clog(clog.size() - 1);
                    likelihood_candidates[c] = c_log;
                    aic_candidates[c] = 2.0 * n_parameters - 2.0 * c_log;
                }
            }

            // Сохраняем статистику для L1
            std::unordered_map<std::string, std::tuple<double, double, double>> L1_stats;
            L1_stats[L1_5p.getDesignated()] = std::make_tuple(
                likelihood_candidates[L1_5p.getDesignated()],
                aic_candidates[L1_5p.getDesignated()],
                1.0);

            for (const auto &c : all_other_candidates)
            {
                double p = compare_aik(aic_candidates[L1_5p.getDesignated()], aic_candidates[c]);
                L1_stats[c] = std::make_tuple(likelihood_candidates[c], aic_candidates[c], p);
            }

            L1_5p.setCandidatesSimilarityStats(L1_stats);
            L1_3p.setCandidatesSimilarityStats(L1_stats);

            // L2 регион
            Eigen::VectorXi L2_changes = mask_changes_of_candidates_or_target(merged_df, L2);
            n_parameters = L2_changes.sum();

            std::vector<std::string> L2_all_candidates = {L2.getDesignated()};
            for (const auto &c : L2.getAlternativeCandidates())
            {
                L2_all_candidates.push_back(c);
            }

            likelihood_candidates.clear();
            aic_candidates.clear();

            for (const auto &c : L2_all_candidates)
            {
                Eigen::VectorXd logp4l = logp4lin(c, p_merged_df, change_probabilities, cache);
                std::vector<double> logp_masked;
                for (int i = 0; i < logp4l.size(); ++i)
                {
                    if (L2_changes(i))
                    {
                        logp_masked.push_back(logp4l(i));
                    }
                }

                Eigen::VectorXd logp4l_masked(logp_masked.size());
                for (size_t i = 0; i < logp_masked.size(); ++i)
                {
                    logp4l_masked(i) = logp_masked[i];
                }

                Eigen::VectorXd clog = clogp4lin(c, merged_df, logp4l_masked, true);
                if (clog.size() > 0)
                {
                    double c_log = clog(clog.size() - 1);
                    likelihood_candidates[c] = c_log;
                    aic_candidates[c] = 2.0 * n_parameters - 2.0 * c_log;
                }
            }

            std::unordered_map<std::string, std::tuple<double, double, double>> L2_stats;
            L2_stats[L2.getDesignated()] = std::make_tuple(
                likelihood_candidates[L2.getDesignated()],
                aic_candidates[L2.getDesignated()],
                1.0);

            for (const auto &c : L2.getAlternativeCandidates())
            {
                double p = compare_aik(aic_candidates[L2.getDesignated()], aic_candidates[c]);
                L2_stats[c] = std::make_tuple(likelihood_candidates[c], aic_candidates[c], p);
            }

            L2.setCandidatesSimilarityStats(L2_stats);
        }
        else
        {
            // 1BP модель
            for (auto &r : regions)
            {
                Eigen::VectorXi r_changes = mask_changes_of_candidates_or_target(merged_df, r);
                int n_parameters = r_changes.sum();

                std::vector<std::string> all_candidates = {r.getDesignated()};
                for (const auto &c : r.getAlternativeCandidates())
                {
                    all_candidates.push_back(c);
                }

                std::unordered_map<std::string, double> likelihood_candidates;
                std::unordered_map<std::string, double> aic_candidates;

                for (const auto &c : all_candidates)
                {
                    Eigen::VectorXd logp4l = logp4lin(c, p_merged_df, change_probabilities, cache);
                    std::vector<double> logp_masked;
                    for (int i = 0; i < logp4l.size(); ++i)
                    {
                        if (r_changes(i))
                        {
                            logp_masked.push_back(logp4l(i));
                        }
                    }

                    Eigen::VectorXd logp4l_masked(logp_masked.size());
                    for (size_t i = 0; i < logp_masked.size(); ++i)
                    {
                        logp4l_masked(i) = logp_masked[i];
                    }

                    Eigen::VectorXd clog = clogp4lin(c, merged_df, logp4l_masked, true);
                    if (clog.size() > 0)
                    {
                        double c_log = clog(clog.size() - 1);
                        likelihood_candidates[c] = c_log;
                        aic_candidates[c] = 2.0 * n_parameters - 2.0 * c_log;
                    }
                }

                std::unordered_map<std::string, std::tuple<double, double, double>> r_stats;
                r_stats[r.getDesignated()] = std::make_tuple(
                    likelihood_candidates[r.getDesignated()],
                    aic_candidates[r.getDesignated()],
                    1.0);

                for (const auto &c : r.getAlternativeCandidates())
                {
                    double p = compare_aik(aic_candidates[r.getDesignated()], aic_candidates[c]);
                    r_stats[c] = std::make_tuple(likelihood_candidates[c], aic_candidates[c], p);
                }

                r.setCandidatesSimilarityStats(r_stats);
            }
        }
    }

    bool designated_candidates_in_same_hierarchy_branch(
        const GenomeView &gen,
        CandidatesHierarchy &lh)
    {

        const auto &regions = gen.getRegions();
        if (regions.size() < 2)
        {
            return false;
        }

        for (size_t i = 1; i < regions.size(); ++i)
        {
            if (!lh.isTotallyDifferent(regions[i - 1].getDesignated(),
                                       regions[i].getDesignated()))
            {
                return true;
            }
        }

        return false;
    }

    Eigen::VectorXd log_values_pc(
        const NamedMatrix &merged_df,
        const Eigen::VectorXd &change_probabilities,
        const Eigen::VectorXi &change_mask,
        bool left_to_right)
    {

        int n_positions = change_mask.sum();

        if (n_positions == 0)
        {
            return Eigen::VectorXd();
        }

        Eigen::VectorXd result(n_positions);

        const auto &seq_change_all = merged_df.getSeqChange();

        std::vector<int> indices;
        indices.reserve(n_positions);
        for (int i = 0; i < change_mask.size(); ++i)
        {
            if (change_mask(i))
            {
                indices.push_back(i);
            }
        }

        double cumulative = 0.0;

        if (left_to_right)
        {
            for (size_t pos = 0; pos < indices.size(); ++pos)
            {
                const int i = indices[pos];
                const double cp = change_probabilities(i);

                double log_val;
                if (cp > PROB_LOG_THRESHOLD)
                {
                    log_val = std::log(cp);
                }
                else
                {
                    log_val = PROB_MINUS_INF;
                }

                if (seq_change_all(i) > 0.5)
                {
                    cumulative += log_val;
                }
                else
                {
                    cumulative -= log_val;
                }

                result(pos) = cumulative;
            }
        }
        else
        {
            for (size_t pos = 0; pos < indices.size(); ++pos)
            {
                const int i = indices[indices.size() - 1 - pos];
                const double cp = change_probabilities(i);

                double log_val;
                if (cp > PROB_LOG_THRESHOLD)
                {
                    log_val = std::log(cp);
                }
                else
                {
                    log_val = PROB_MINUS_INF;
                }

                if (seq_change_all(i))
                {
                    cumulative += log_val;
                }
                else
                {
                    cumulative -= log_val;
                }

                result(pos) = cumulative;
            }
        }

        return result;
    }

    Eigen::VectorXd log_values_pc2l(
        const std::string &l,
        const NamedMatrix &merged_df,
        const NamedMatrix &p_merged_df,
        const Eigen::VectorXi &change_mask,
        bool left_to_right)
    {

        // Подсчитываем количество активных позиций
        int n_positions = change_mask.sum();

        if (n_positions == 0)
        {
            return Eigen::VectorXd();
        }

        // Получаем изменения целевой последовательности
        const auto &seq_change_all = merged_df.getSeqChange();

        // Получаем индекс линии
        int col_idx = p_merged_df.getColIndex(l);
        if (col_idx < 0 || !p_merged_df.isLineageColumn(col_idx))
        {
            throw std::runtime_error("Lineage '" + l + "' not found in p_merged_df lineage columns");
        }

        // Получаем данные линии
        auto lineage_data = p_merged_df.lineageData();

        // Собираем индексы, где change_mask == true
        std::vector<int> indices;
        indices.reserve(n_positions);
        for (int i = 0; i < change_mask.size(); ++i)
        {
            if (change_mask(i))
            {
                indices.push_back(i);
            }
        }

        // Предварительно вычисляем log_probabilities для всех нужных позиций
        std::vector<double> logp_values;
        logp_values.reserve(n_positions);

        for (int idx : indices)
        {
            double p_val = lineage_data(idx, col_idx);

            double log_val;
            if (p_val > PROB_LOG_THRESHOLD)
            {
                log_val = std::log(p_val);
            }
            else
            {
                log_val = PROB_MINUS_INF;
            }

            logp_values.push_back(log_val);
        }

        // Кумулятивная сумма
        Eigen::VectorXd result(n_positions);
        double cumulative = 0.0;

        if (left_to_right)
        {
            for (int pos = 0; pos < n_positions; ++pos)
            {
                int original_idx = indices[pos];
                double log_val = logp_values[pos];

                if (seq_change_all(original_idx) > 0.5)
                {
                    cumulative += log_val;
                }
                else
                {
                    cumulative -= log_val;
                }

                result(pos) = cumulative;
            }
        }
        else
        {
            for (int pos = n_positions - 1; pos >= 0; --pos)
            {
                int original_idx = indices[pos];
                double log_val = logp_values[pos];

                if (seq_change_all(original_idx))
                {
                    cumulative += log_val;
                }
                else
                {
                    cumulative -= log_val;
                }

                result(pos) = cumulative;
            }
        }

        return result;
    }

} // namespace recombinhunt