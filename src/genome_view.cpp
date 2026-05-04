#include "recombinhunt/genome_view.hpp"
#include "recombinhunt/utils.hpp"
#include <algorithm>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <Eigen/Dense>

namespace recombinhunt
{
    GenomeView::GenomeView(NamedMatrixPtr merged_df)
        : merged_df(std::move(merged_df)), num_genome_positions_(0), len_of_t_(0)
    {
        if (!this->merged_df) {
            return;
        }

        num_genome_positions_ = this->merged_df->data.rows();

        const auto &seq_change = this->merged_df->getSeqChange();
        len_of_t_ = seq_change.sum();
    }


    // addRegion
    void GenomeView::addRegion(const Region &region)
    {
        regions_.push_back(region);

        // Сортировка регионов по pos_start
        std::sort(regions_.begin(), regions_.end(),
                  [](const Region &a, const Region &b)
                  {
                      return a.getPosStart() < b.getPosStart();
                  });

        // Сохраняем информацию о длинах до заполнения разрывов
        region_lengths_pre_gap_resolution_.push_back(
            {region.getTPosStart(), region.getTPosEnd()});
        std::sort(region_lengths_pre_gap_resolution_.begin(),
                  region_lengths_pre_gap_resolution_.end());

        // Сохраняем историю разрывов
        if (regions_.size() > 1)
        {
            auto bps = breakpointsInT();
            if (!bps.empty())
            {
                gap_history_pos_t_.push_back(bps.back());
            }
        }
    }

    int GenomeView::numberOfRegions() const
    {
        return static_cast<int>(regions_.size());
    }

    int GenomeView::numberOfBreakpoints() const
    {
        return std::max(0, static_cast<int>(regions_.size()) - 1);
    }

    std::vector<std::pair<int, int>> GenomeView::breakpoints() const
    {
        if (numberOfBreakpoints() <= 0)
        {
            return {};
        }

        std::vector<std::pair<int, int>> result;
        for (size_t i = 0; i < regions_.size() - 1; ++i)
        {
            int end1 = regions_[i].getGenomicEnd() - 1;
            int start2 = regions_[i + 1].getGenomicStart();
            result.emplace_back(end1, start2);
        }
        return result;
    }

    std::vector<std::pair<int, int>> GenomeView::breakpointsInT() const
    {
        if (numberOfBreakpoints() <= 0)
        {
            return {};
        }

        std::vector<std::pair<int, int>> result;
        for (size_t i = 0; i < regions_.size() - 1; ++i)
        {
            int end1 = regions_[i].getTPosEnd() - 1;
            int start2 = regions_[i + 1].getTPosStart();
            result.emplace_back(end1, start2);
        }
        return result;
    }

    std::vector<std::string> GenomeView::contributingLineages() const
    {
        std::vector<std::string> result;
        for (const auto &region : regions_)
        {
            result.push_back(region.getDesignated());
        }
        return result;
    }

    std::vector<std::vector<std::string>> GenomeView::listGoodAlternativeCandidates() const
    {
        std::vector<std::vector<std::string>> result;

        // Получаем уникальные регионы (для 2BP модели берем первые два)
        int num_to_take = std::min(2, static_cast<int>(regions_.size()));
        for (int i = 0; i < num_to_take; ++i)
        {
            const Region *master_region = regions_[i].getMasterRegion();
            if (master_region != nullptr)
            {
                result.push_back(master_region->getGoodAlternativeCandidates());
            }
            else
            {
                result.push_back(regions_[i].getGoodAlternativeCandidates());
            }
        }

        return result;
    }

    int GenomeView::lenFreeRegion() const
    {
        Eigen::VectorXi mask_free = Eigen::VectorXi::Ones(num_genome_positions_);
        for (const auto &region : regions_)
        {
            int start = region.getPosStart();
            int end = region.getPosEnd();
            if (start < end && start >= 0 && end <= num_genome_positions_)
            {
                mask_free.segment(start, end - start).setZero();
            }
        }
        return static_cast<int>(mask_free.sum());
    }

    int GenomeView::lenFreeRegionOfT() const
    {
        const auto &seq_change = merged_df->getSeqChange();
        Eigen::VectorXd uncovered_genome_mask = seq_change;

        for (const auto &region : regions_)
        {
            int start = region.getPosStart();
            int end = region.getPosEnd();
            if (start < end && start >= 0 && end <= num_genome_positions_)
            {
                uncovered_genome_mask.segment(start, end - start).setZero();
            }
        }

        return static_cast<int>(uncovered_genome_mask.sum());
    }

    std::optional<std::pair<int, int>> GenomeView::freeRegion() const
    {
        Eigen::VectorXi mask_free = Eigen::VectorXi::Ones(num_genome_positions_);
        for (const auto &region : regions_)
        {
            int start = region.getPosStart();
            int end = region.getPosEnd();
            if (start < end && start >= 0 && end <= num_genome_positions_)
            {
                mask_free.segment(start, end - start).setZero();
            }
        }

        int free_sum = static_cast<int>(mask_free.sum());
        if (free_sum == 0)
        {
            return std::nullopt;
        }

        // Находим первый и последний свободный индекс
        int first_free = -1;
        int last_free = -1;
        for (int i = 0; i < mask_free.size(); ++i)
        {
            if (mask_free(i))
            {
                if (first_free == -1)
                    first_free = i;
                last_free = i;
            }
        }

        if (first_free == -1)
        {
            return std::nullopt;
        }

        return std::make_pair(first_free, last_free + 1);
    }

    std::vector<int> GenomeView::freeChangesOfT() const
    {
        const auto &seq_change = merged_df->getSeqChange();
        Eigen::VectorXi mask_free = Eigen::VectorXi::Ones(num_genome_positions_);

        for (const auto &region : regions_)
        {
            int start = region.getPosStart();
            int end = region.getPosEnd();
            if (start < end && start >= 0 && end <= num_genome_positions_)
            {
                mask_free.segment(start, end - start).setZero();
            }
        }

        // mask_free && seq_change
        Eigen::VectorXi free_changes = ((mask_free.array() > 0) && (seq_change.array() > 0.5)).cast<int>();

        std::vector<int> result;
        for (int i = 0; i < free_changes.size(); ++i)
        {
            if (free_changes(i))
            {
                result.push_back(i);
            }
        }
        return result;
    }

    std::pair<Region, Region> GenomeView::extendableRegions()
    {
        if (regions_.empty())
        {
            throw std::invalid_argument("This genome is empty.");
        }

        int free_len = lenFreeRegion();
        if (free_len == 0)
        {
            throw std::invalid_argument("Current regions already cover the entire genome.");
        }

        if (regions_.size() == 1)
        {
            return {regions_[0], regions_[0]};
        }

        auto free_reg = freeRegion();
        if (!free_reg.has_value())
        {
            throw std::invalid_argument("Current regions already cover the entire genome.");
        }

        int l_edge = free_reg->first;
        int r_edge = free_reg->second;

        // Находим левый регион (тот, чей pos_end == l_edge)
        Region *left_region = nullptr;
        for (auto &region : regions_)
        {
            if (region.getPosEnd() == l_edge)
            {
                left_region = &region;
                break;
            }
        }

        // Находим правый регион (тот, чей pos_start == r_edge)
        Region *right_region = nullptr;
        for (auto &region : regions_)
        {
            if (region.getPosStart() == r_edge)
            {
                right_region = &region;
                break;
            }
        }

        if (left_region == nullptr || right_region == nullptr)
        {
            throw std::invalid_argument("Could not find regions surrounding free region.");
        }

        return {*left_region, *right_region};
    }

    std::vector<int> GenomeView::positionsOfT() const
    {
        const auto &seq_change = merged_df->getSeqChange();
        std::vector<int> result;
        for (int i = 0; i < seq_change.size(); ++i)
        {
            if (seq_change(i))
            {
                result.push_back(i);
            }
        }
        return result;
    }

    void GenomeView::updateTrueGenomicEnd(int genome_length)
    {
        for (auto &region : regions_)
        {
            if (region.getPosEnd() == num_genome_positions_)
            {
                region.setGenomicEnd(genome_length);
            }
        }
    }

    std::string GenomeView::describe() const
    {
        std::stringstream ss;
        ss << "target length : " << len_of_t_ << "\n";
        ss << "designated candidates : ";
        for (size_t i = 0; i < regions_.size(); ++i)
        {
            if (i > 0)
                ss << " + ";
            ss << regions_[i].getDesignated();
        }
        ss << "\n";
        ss << "region details : \n";

        for (size_t i = 0; i < regions_.size(); ++i)
        {
            ss << "  " << (i + 1) << ":\n";
            ss << "    " << regions_[i].describe() << "\n";
        }

        return ss.str();
    }

    std::string GenomeView::toString() const
    {
        std::stringstream ss;
        ss << "GenomeView(num_genome_positions=" << num_genome_positions_
           << ", target_length=" << len_of_t_
           << ", num_regions=" << regions_.size() << ")";
        return ss.str();
    }

} // namespace recombinhunt