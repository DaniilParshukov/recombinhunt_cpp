#pragma once
#include <Eigen/Dense>
#include <string>
#include <vector>
#include <unordered_map>
#include <memory>

namespace recombinhunt {

// Структура для хранения матрицы с метаданными 
struct NamedMatrix {
    Eigen::MatrixXd data;
    std::vector<std::string> row_names;
    std::vector<std::string> col_names;
    std::unordered_map<std::string, int> row_index;
    std::unordered_map<std::string, int> col_index;
    
    NamedMatrix() = default;

    bool isLineageColumn(int col_idx) const {
        return col_idx >= 0 && col_idx < getNumLineages();
    }
    
    int getRowIndex(const std::string& name) const {
        auto it = row_index.find(name);
        return (it != row_index.end()) ? it->second : -1;
    }
    
    int getColIndex(const std::string& name) const {
        auto it = col_index.find(name);
        return (it != col_index.end()) ? it->second : -1;
    }

    int getNumLineages() const {
        return std::max(0, static_cast<int>(data.cols()) - 2);
    }

    // Возвращаем Eigen::VectorXd (копию) вместо Block
    Eigen::VectorXd getSeqChange() const {
        int seq_col = getNumLineages() + 1;
        return data.col(seq_col);
    }
    
    Eigen::VectorXd getPositions() const {
        int pos_col = getNumLineages();
        return data.col(pos_col);
    }
    
    const Eigen::MatrixXd& lineageData() const {
        return data;
    }
    
    Eigen::MatrixXd& lineageData() {
        return data;
    }
    
    double at(int row, int col) const { return data(row, col); }
    
    double at(const std::string& row, const std::string& col) const {
        int r = getRowIndex(row);
        int c = getColIndex(col);
        return (r >= 0 && c >= 0) ? data(r, c) : 0.0;
    }
};


// Алиас для разделяемого владения
using NamedMatrixPtr = std::shared_ptr<NamedMatrix>;


// Структура для кэша с shared_ptr
class Cache {
private:
    std::unordered_map<std::string, std::shared_ptr<Eigen::MatrixXd>> matrices_;
    
public:
    void storeMatrix(const std::string& key, const Eigen::MatrixXd& m) {
        matrices_[key] = std::make_shared<Eigen::MatrixXd>(m);
    }
    
    std::shared_ptr<Eigen::MatrixXd> getMatrix(const std::string& key) {
        auto it = matrices_.find(key);
        return (it != matrices_.end()) ? it->second : nullptr;
    }
    
    void clear() { matrices_.clear(); }
};

// Результат поиска кандидатов (4 элемента: имена, максимумы, позиции, матрица вероятностей)
using CandidatesResult = std::tuple<
    std::vector<std::string>, // names
    Eigen::VectorXd,          // max_likelihoods
    std::vector<int>,         // max_positions
    Eigen::MatrixXd           // likelihood_matrix
    >;

// Результат поиска с направлением (5 элементов: имена, максимумы, позиции, матрица вероятностей + direction)
using CandidatesResultWithDir = std::tuple<
    std::vector<std::string>, // names
    Eigen::VectorXd,          // max_likelihoods
    std::vector<int>,         // max_positions
    Eigen::MatrixXd,          // likelihood_matrix
    int                       // direction
    >;

} // namespace recombinhunt