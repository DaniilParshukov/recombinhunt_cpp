#ifndef RECOMBINHUNT_GENOME_VIEW_H
#define RECOMBINHUNT_GENOME_VIEW_H

#include "recombinhunt/region.hpp"
#include "recombinhunt/types.hpp"
#include <vector>
#include <optional>
#include <utility>
#include <Eigen/Dense>

namespace recombinhunt
{

    /**
     * Управляет набором регионов, покрывающих геном.
     */
    class GenomeView
    {
    public:
        explicit GenomeView(NamedMatrixPtr merged_df);
        GenomeView() = default;

        GenomeView(GenomeView &&other) noexcept = default;
        GenomeView &operator=(GenomeView &&other) noexcept = default;

        GenomeView(const GenomeView &other) = default;
        GenomeView &operator=(const GenomeView &other) = default;

        // Добавление региона
        void addRegion(const Region &region);

        // Получение регионов
        const std::vector<Region> &getRegions() const { return regions_; }
        std::vector<Region> &getRegions() { return regions_; }

        // Количество регионов
        int numberOfRegions() const;

        // Количество точек разрыва
        int numberOfBreakpoints() const;

        // Точки разрыва
        std::vector<std::pair<int, int>> breakpoints() const;
        std::vector<std::pair<int, int>> breakpointsInT() const;

        // Список линий-участников
        std::vector<std::string> contributingLineages() const;

        // Хорошие альтернативные кандидаты для каждого региона
        std::vector<std::vector<std::string>> listGoodAlternativeCandidates() const;

        // Работа со свободными регионами
        int lenFreeRegion() const;
        int lenFreeRegionOfT() const;
        std::optional<std::pair<int, int>> freeRegion() const;
        std::vector<int> freeChangesOfT() const;

        // Расширяемые регионы
        std::pair<Region, Region> extendableRegions();

        // Позиции изменений в целевой последовательности
        std::vector<int> positionsOfT() const;

        // Обновление геномных координат
        void updateTrueGenomicEnd(int genome_length);

        // Вспомогательные методы
        std::string describe() const;
        std::string toString() const;

        // Статистика для отладки
        const std::vector<std::pair<int, int>> &getRegionLengthsPreGapResolution() const
        {
            return region_lengths_pre_gap_resolution_;
        }

        const std::vector<std::pair<int, int>> &getGapHistoryPosT() const
        {
            return gap_history_pos_t_;
        }

        // Получение merged_df
        const NamedMatrix &getMergedDf() const { return *merged_df; }
        int getNumGenomePositions() const { return num_genome_positions_; }
        int getLenOfT() const { return len_of_t_; }

        // Метод для проверки, можно ли расширить регионы
        bool hasFreeRegion() const { return lenFreeRegion() > 0; }

    private:
        NamedMatrixPtr merged_df; // Разделяемые данные
        int num_genome_positions_; // Количество позиций в геноме
        int len_of_t_;             // Длина целевой последовательности

        // Регионы, упорядоченные по pos_start
        std::vector<Region> regions_; 

        // Отладочная информация
        std::vector<std::pair<int, int>> gap_history_pos_t_;                 // История разрывов в координатах t
        std::vector<std::pair<int, int>> region_lengths_pre_gap_resolution_; // Длины регионов до заполнения разрывов
    };

} // namespace recombinhunt

#endif // RECOMBINHUNT_GENOME_VIEW_H