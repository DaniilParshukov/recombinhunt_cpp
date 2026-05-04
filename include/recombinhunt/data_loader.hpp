#pragma once
#include "recombinhunt/types.hpp"
#include <Eigen/Dense>
#include <string>
#include <vector>
#include <unordered_map>
#include <memory>
#include <filesystem>

namespace arrow
{
    class Schema;
    class Table;
    class Array;
} // namespace arrow

namespace recombinhunt
{

    class DataLoader
    {
    public:
        /**
         * @brief Оптимизированная загрузка Parquet в NamedMatrix
         *
         * Оптимизации:
         * - Чтение колонок по одной (экономия пиковой памяти)
         * - Прямое копирование через Eigen::Map (SIMD-векторизация)
         * - Немедленное освобождение Arrow буферов
         *
         * @param filePath Путь к файлу (без расширения)
         * @param asBoolean Конвертировать в boolean (0.5 -> 1.0)
         * @return NamedMatrix с загруженными данными
         */
        static NamedMatrix loadParquetToNamedMatrix(const std::string &filePath, bool asBoolean = false);

        static Eigen::MatrixXd loadParquetToMatrix(
            const std::string &filePath,
            std::vector<std::string> *columnNames,
            std::vector<std::string> *rowNames);

            static Eigen::MatrixXd loadParquetToBooleanMatrix(
                const std::string &filePath,
                std::vector<std::string> *columnNames,
                std::vector<std::string> *rowNames);

        static Eigen::VectorXd loadParquetToVector(
            const std::string &filePath,
            const std::string &columnName,
            std::vector<std::string> *rowNames);

        static std::unordered_map<std::string, std::vector<std::string>> loadAliasKey(const std::string &filePath);

        static std::vector<std::string> getColumnNames(const std::shared_ptr<arrow::Schema> &schema);
    };

} // namespace recombinhunt