#include "recombinhunt/data_loader.hpp"
#include <fstream>
#include <nlohmann/json.hpp>
#include <arrow/api.h>
#include <arrow/io/api.h>
#include <parquet/arrow/reader.h>
#include <arrow/filesystem/localfs.h>
#include <iostream>

namespace recombinhunt
{

    using json = nlohmann::json;

    // Вспомогательная функция для конвертации Arrow Table -> Eigen Matrix
    static Eigen::MatrixXd arrowTableToEigenMatrix(
        const std::shared_ptr<arrow::Table> &table,
        std::vector<std::string> *columnNames,
        std::vector<std::string> *rowNames)
    {
        int64_t num_rows = table->num_rows();
        int num_cols = table->num_columns();

        Eigen::MatrixXd result(num_rows, num_cols);

        for (int j = 0; j < num_cols; ++j)
        {
            auto column = table->column(j);
            auto array = column->chunk(0);

            if (array->type_id() == arrow::Type::DOUBLE)
            {
                auto double_array = std::static_pointer_cast<arrow::DoubleArray>(array);
                for (int64_t i = 0; i < num_rows; ++i)
                {
                    result(i, j) = double_array->Value(i);
                }
            }
            else if (array->type_id() == arrow::Type::FLOAT)
            {
                auto float_array = std::static_pointer_cast<arrow::FloatArray>(array);
                for (int64_t i = 0; i < num_rows; ++i)
                {
                    result(i, j) = static_cast<double>(float_array->Value(i));
                }
            }
            else if (array->type_id() == arrow::Type::INT64)
            {
                auto int_array = std::static_pointer_cast<arrow::Int64Array>(array);
                for (int64_t i = 0; i < num_rows; ++i)
                {
                    result(i, j) = static_cast<double>(int_array->Value(i));
                }
            }
            else if (array->type_id() == arrow::Type::INT32)
            {
                auto int_array = std::static_pointer_cast<arrow::Int32Array>(array);
                for (int64_t i = 0; i < num_rows; ++i)
                {
                    result(i, j) = static_cast<double>(int_array->Value(i));
                }
            }
            else if (array->type_id() == arrow::Type::INT16)
            {
                auto int_array = std::static_pointer_cast<arrow::Int16Array>(array);
                for (int64_t i = 0; i < num_rows; ++i)
                {
                    result(i, j) = static_cast<double>(int_array->Value(i));
                }
            }
            else if (array->type_id() == arrow::Type::INT8)
            {
                auto int_array = std::static_pointer_cast<arrow::Int8Array>(array);
                for (int64_t i = 0; i < num_rows; ++i)
                {
                    result(i, j) = static_cast<double>(int_array->Value(i));
                }
            }
            else if (array->type_id() == arrow::Type::UINT64)
            {
                auto int_array = std::static_pointer_cast<arrow::UInt64Array>(array);
                for (int64_t i = 0; i < num_rows; ++i)
                {
                    result(i, j) = static_cast<double>(int_array->Value(i));
                }
            }
            else if (array->type_id() == arrow::Type::UINT32)
            {
                auto int_array = std::static_pointer_cast<arrow::UInt32Array>(array);
                for (int64_t i = 0; i < num_rows; ++i)
                {
                    result(i, j) = static_cast<double>(int_array->Value(i));
                }
            }
            else if (array->type_id() == arrow::Type::BOOL)
            {
                auto bool_array = std::static_pointer_cast<arrow::BooleanArray>(array);
                for (int64_t i = 0; i < num_rows; ++i)
                {
                    result(i, j) = bool_array->Value(i) ? 1.0 : 0.0;
                }
            }
            else if (array->type_id() == arrow::Type::STRING)
            {
                for (int64_t i = 0; i < num_rows; ++i)
                {
                    result(i, j) = 0.0;
                }
            }
            else if (array->type_id() == arrow::Type::TIMESTAMP)
            {
                auto ts_array = std::static_pointer_cast<arrow::TimestampArray>(array);
                for (int64_t i = 0; i < num_rows; ++i)
                {
                    result(i, j) = static_cast<double>(ts_array->Value(i));
                }
            }
            else
            {
                for (int64_t i = 0; i < num_rows; ++i)
                {
                    result(i, j) = 0.0;
                }
            }
        }

        if (columnNames)
        {
            for (const auto &field : table->schema()->fields())
            {
                columnNames->push_back(field->name());
            }
        }

        if (rowNames)
        {
            for (int64_t i = 0; i < num_rows; ++i)
            {
                rowNames->push_back(std::to_string(i));
            }
        }

        return result;
    }

    // Загрузка Parquet в NamedMatrix
    NamedMatrix DataLoader::loadParquetToNamedMatrix(const std::string &filePath, bool asBoolean)
    {
        NamedMatrix result;

        // Шаг 1: Определение пути к файлу
        std::string parquetPath = filePath;
        if (parquetPath.find(".parquet") == std::string::npos)
        {
            parquetPath += ".parquet";
        }

        if (!std::filesystem::exists(parquetPath))
        {
            throw std::runtime_error("Parquet file not found: " + parquetPath);
        }

        // Шаг 2: Открытие Parquet файла
        arrow::MemoryPool *pool = arrow::default_memory_pool();

        std::unique_ptr<parquet::ParquetFileReader> parquet_reader;
        try
        {
            parquet_reader = parquet::ParquetFileReader::OpenFile(parquetPath);
        }
        catch (const std::exception &e)
        {
            throw std::runtime_error("Failed to open Parquet file: " + parquetPath + " - " + e.what());
        }

        std::unique_ptr<parquet::arrow::FileReader> arrow_reader;
        PARQUET_THROW_NOT_OK(
            parquet::arrow::FileReader::Make(pool, std::move(parquet_reader), &arrow_reader));

        // Шаг 3: Чтение метаданных
        std::shared_ptr<arrow::Schema> schema;
        PARQUET_THROW_NOT_OK(arrow_reader->GetSchema(&schema));

        auto metadata = arrow_reader->parquet_reader()->metadata();
        int num_cols = schema->num_fields();
        int64_t num_rows = metadata->num_rows();

        if (num_rows == 0 || num_cols == 0)
        {
            throw std::runtime_error("Empty Parquet file: " + parquetPath);
        }

        // Шаг 4: Получение имён колонок
        result.col_names = getColumnNames(schema);

        // Шаг 5: Чтение индексов строк
        bool has_index_column = false;
        int index_col_idx = -1;

        for (int j = 0; j < num_cols; ++j)
        {
            const std::string &col_name = result.col_names[j];
            if (col_name == "__index_level_0__" || col_name == "index")
            {
                has_index_column = true;
                index_col_idx = j;
                break;
            }
        }

        if (has_index_column)
        {
            result.col_names.erase(result.col_names.begin() + index_col_idx);
        }

        int data_cols = has_index_column ? num_cols - 1 : num_cols;
        result.data = Eigen::MatrixXd(num_rows, data_cols);
        result.row_names.reserve(num_rows);

        // Шаг 7: Чтение колонки индексов
        if (has_index_column)
        {
            std::shared_ptr<arrow::ChunkedArray> index_column;
            PARQUET_THROW_NOT_OK(arrow_reader->ReadColumn(index_col_idx, &index_column));

            auto array = index_column->chunk(0);

            if (array->type_id() == arrow::Type::STRING)
            {
                auto string_array = std::static_pointer_cast<arrow::StringArray>(array);
                for (int64_t i = 0; i < num_rows; ++i)
                {
                    result.row_names.push_back(string_array->GetString(i));
                }
            }
            else if (array->type_id() == arrow::Type::INT64)
            {
                auto int_array = std::static_pointer_cast<arrow::Int64Array>(array);
                for (int64_t i = 0; i < num_rows; ++i)
                {
                    result.row_names.push_back(std::to_string(int_array->Value(i)));
                }
            }
            else
            {
                for (int64_t i = 0; i < num_rows; ++i)
                {
                    result.row_names.push_back(std::to_string(i));
                }
            }

            index_column.reset();
        }
        else
        {
            for (int64_t i = 0; i < num_rows; ++i)
            {
                result.row_names.push_back(std::to_string(i));
            }
        }

        // Шаг 8: Чтение данных колонка за колонкой
        int eigen_col = 0;

        for (int j = 0; j < num_cols; ++j)
        {
            if (j == index_col_idx)
            {
                continue;
            }

            std::shared_ptr<arrow::ChunkedArray> column;
            PARQUET_THROW_NOT_OK(arrow_reader->ReadColumn(j, &column));

            auto array = column->chunk(0);

            if (array->type_id() == arrow::Type::DOUBLE)
            {
                auto double_array = std::static_pointer_cast<arrow::DoubleArray>(array);
                const double *data = double_array->raw_values();
                result.data.col(eigen_col) = Eigen::Map<const Eigen::VectorXd>(data, num_rows);
            }
            else if (array->type_id() == arrow::Type::FLOAT)
            {
                auto float_array = std::static_pointer_cast<arrow::FloatArray>(array);
                const float *data = float_array->raw_values();
                for (int64_t i = 0; i < num_rows; ++i)
                {
                    result.data(i, eigen_col) = static_cast<double>(data[i]);
                }
            }
            else if (array->type_id() == arrow::Type::INT64)
            {
                auto int_array = std::static_pointer_cast<arrow::Int64Array>(array);
                const int64_t *data = int_array->raw_values();
                for (int64_t i = 0; i < num_rows; ++i)
                {
                    result.data(i, eigen_col) = static_cast<double>(data[i]);
                }
            }
            else if (array->type_id() == arrow::Type::INT32)
            {
                auto int_array = std::static_pointer_cast<arrow::Int32Array>(array);
                const int32_t *data = int_array->raw_values();
                for (int64_t i = 0; i < num_rows; ++i)
                {
                    result.data(i, eigen_col) = static_cast<double>(data[i]);
                }
            }
            else if (array->type_id() == arrow::Type::BOOL)
            {
                auto bool_array = std::static_pointer_cast<arrow::BooleanArray>(array);
                for (int64_t i = 0; i < num_rows; ++i)
                {
                    result.data(i, eigen_col) = bool_array->Value(i) ? 1.0 : 0.0;
                }
            }
            else
            {
                throw std::runtime_error("Unsupported Arrow type: " + std::to_string(array->type_id()));
            }

            column.reset();
            ++eigen_col;
        }

        if (asBoolean)
        {
            result.data = (result.data.array() > 0.5).cast<double>();
        }

        for (size_t i = 0; i < result.row_names.size(); ++i)
        {
            result.row_index[result.row_names[i]] = static_cast<int>(i);
        }
        for (size_t j = 0; j < result.col_names.size(); ++j)
        {
            result.col_index[result.col_names[j]] = static_cast<int>(j);
        }

        return result;
    }

    // Загрузка Parquet в матрицу
    Eigen::MatrixXd DataLoader::loadParquetToMatrix(
        const std::string &filePath,
        std::vector<std::string> *columnNames,
        std::vector<std::string> *rowNames)
    {
        arrow::MemoryPool *pool = arrow::default_memory_pool();
        std::unique_ptr<parquet::arrow::FileReader> reader;

        PARQUET_THROW_NOT_OK(
            parquet::arrow::FileReader::Make(pool,
                                             parquet::ParquetFileReader::OpenFile(filePath),
                                             &reader));

        std::shared_ptr<arrow::Table> table;
        PARQUET_THROW_NOT_OK(reader->ReadTable(&table));

        return arrowTableToEigenMatrix(table, columnNames, rowNames);
    }

    // Загрузка Parquet в булевую матрицу
    Eigen::MatrixXd DataLoader::loadParquetToBooleanMatrix(
        const std::string &filePath,
        std::vector<std::string> *columnNames,
        std::vector<std::string> *rowNames)
    {
        Eigen::MatrixXd matrix = loadParquetToMatrix(filePath, columnNames, rowNames);

        for (int i = 0; i < matrix.rows(); ++i)
        {
            for (int j = 0; j < matrix.cols(); ++j)
            {
                matrix(i, j) = (matrix(i, j) > 0.5) ? 1.0 : 0.0;
            }
        }

        return matrix;
    }

    // Загрузка Parquet в вектор
    Eigen::VectorXd DataLoader::loadParquetToVector(
        const std::string &filePath,
        const std::string &columnName,
        std::vector<std::string> *rowNames)
    {
        std::vector<std::string> columnNames;
        Eigen::MatrixXd matrix = loadParquetToMatrix(filePath, &columnNames, rowNames);

        if (matrix.cols() == 0)
        {
            throw std::runtime_error("Empty matrix loaded from " + filePath);
        }

        if (!columnName.empty())
        {
            for (size_t i = 0; i < columnNames.size(); ++i)
            {
                if (columnNames[i] == columnName)
                {
                    return matrix.col(i);
                }
            }
            throw std::runtime_error("Column " + columnName + " not found in " + filePath);
        }

        return matrix.col(0);
    }

    // Загрузка alias_key.json
    std::unordered_map<std::string, std::vector<std::string>> DataLoader::loadAliasKey(const std::string &filePath)
    {
        std::ifstream file(filePath);
        if (!file.is_open())
        {
            throw std::runtime_error("Cannot open alias_key.json: " + filePath);
        }

        json aliasKeyJson;
        file >> aliasKeyJson;

        std::unordered_map<std::string, std::vector<std::string>> result;

        for (auto &[key, value] : aliasKeyJson.items())
        {
            std::vector<std::string> values;

            if (value.is_string())
            {
                std::string val = value.get<std::string>();
                if (!val.empty())
                {
                    values.push_back(val);
                }
            }
            else if (value.is_array())
            {
                for (const auto &item : value)
                {
                    if (item.is_string())
                    {
                        std::string val = item.get<std::string>();
                        if (!val.empty())
                        {
                            values.push_back(val);
                        }
                    }
                }
            }

            if (!values.empty())
            {
                result[key] = values;
            }
        }

        return result;
    }

    // Получение имен колонок из схемы
    std::vector<std::string> DataLoader::getColumnNames(const std::shared_ptr<arrow::Schema> &schema)
    {
        std::vector<std::string> names;
        for (int i = 0; i < schema->num_fields(); ++i)
        {
            names.push_back(schema->field(i)->name());
        }
        return names;
    }

} // namespace recombinhunt