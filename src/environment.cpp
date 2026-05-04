#include "recombinhunt/environment.hpp"
#include "recombinhunt/data_loader.hpp"
#include <fstream>
#include <sstream>
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <iomanip>
#include <cctype>

namespace recombinhunt
{

    namespace fs = std::filesystem;

    // CandidatesHierarchyFactory Implementation
    std::unordered_map<std::string, CandidatesHierarchyFactory::CreatorFunc> &
    CandidatesHierarchyFactory::getCreators()
    {
        static std::unordered_map<std::string, CreatorFunc> creators;
        return creators;
    }

    void CandidatesHierarchyFactory::registerCreator(const std::string &className, CreatorFunc creator) {
        getCreators()[className] = creator;
    }

    std::shared_ptr<CandidatesHierarchy> CandidatesHierarchyFactory::create(
        const std::string &className, const json &args, Environment *env) {
        
        static bool initialized = false;
        if (!initialized) {
            registerCreator("PangoLineageHierarchy", 
                [](const json &args, Environment *env) -> std::shared_ptr<CandidatesHierarchy> {
                    std::string aliasKeyPath = "alias_key.json";
                    if (args.is_array() && args.size() > 0 && args[0].is_string()) {
                        aliasKeyPath = args[0].get<std::string>();
                    }
                    return std::make_shared<PangoLineageHierarchy>(aliasKeyPath, env);
                });
            initialized = true;
        }
        
        auto it = getCreators().find(className);
        if (it != getCreators().end()) {
            return it->second(args, env);
        }
        return nullptr;
    }

    // PangoLineageHierarchy Implementation
    PangoLineageHierarchy::PangoLineageHierarchy(const std::string &aliasKeyFilePath,
                                                 Environment *environment)
        : CandidatesHierarchy(), environment_(environment)
    {

        aliasKey_ = DataLoader::loadAliasKey(aliasKeyFilePath);

        for (auto it = aliasKey_.begin(); it != aliasKey_.end();)
        {
            if (it->second.empty() ||
                (it->second.size() == 1 && (it->second[0].empty() || it->second[0] == "")))
            {
                it = aliasKey_.erase(it);
            }
            else
            {
                ++it;
            }
        }

        buildInvertedMapping();
    }

    void PangoLineageHierarchy::buildInvertedMapping()
    {
        invertedAliasKey_.clear();
        for (const auto &[alias, fullNames] : aliasKey_)
        {
            for (const auto &fullName : fullNames)
            {
                invertedAliasKey_[fullName].push_back(alias);
            }
        }
    }

    std::string PangoLineageHierarchy::normalizeLineage(const std::string &lineage) const
    {
        std::string result = lineage;

        if (result.size() >= 2 && result.substr(result.size() - 2) == ".*")
        {
            result = result.substr(0, result.size() - 2);
        }
        else if (!result.empty() && result.back() == '*')
        {
            result = result.substr(0, result.size() - 1);
        }

        return result;
    }

    std::pair<std::string, std::string> PangoLineageHierarchy::splitPrefixPostfix(const std::string &lineage) const
    {
        size_t dotPos = lineage.find('.');
        if (dotPos == std::string::npos)
        {
            return {lineage, ""};
        }
        return {lineage.substr(0, dotPos), lineage.substr(dotPos)};
    }

    std::string PangoLineageHierarchy::selectFromAliasList(const std::string &prefix,
                                                           const std::vector<std::string> &candidates) const
    {
        if (candidates.empty())
            return prefix;

        for (const auto &cand : candidates)
        {
            if (cand.empty())
                continue;
            char firstChar = static_cast<char>(std::toupper(cand[0]));
            if (firstChar != 'X')
            {
                return cand;
            }
        }
        return candidates[0];
    }

    std::string PangoLineageHierarchy::unfoldLineage(const std::string &lineage) const
    {
        std::string lin = lineage;
        std::transform(lin.begin(), lin.end(), lin.begin(), ::toupper);

        if (lin.empty() || lin[0] == 'X')
        {
            return lin;
        }

        auto [prefix, postfix] = splitPrefixPostfix(lin);

        std::string star = "";
        size_t starPos = prefix.find('*');
        if (starPos != std::string::npos)
        {
            star = "*";
            prefix = prefix.substr(0, starPos);
        }

        auto it = aliasKey_.find(prefix);
        if (it != aliasKey_.end() && !it->second.empty())
        {
            std::string unfolded = selectFromAliasList(prefix, it->second);
            return unfolded + postfix + star;
        }

        return prefix + postfix + star;
    }

    bool PangoLineageHierarchy::isSublineage(const std::string &lin1, const std::string &ofLin2) const
    {
        std::string child = unfoldLineage(normalizeLineage(lin1));
        std::string parent = unfoldLineage(normalizeLineage(ofLin2));

        if (parent.empty() || child.empty())
            return false;
        return child.find(parent) != std::string::npos && child != parent;
    }

    bool PangoLineageHierarchy::isSameLineage(const std::string &lin1, const std::string &asLin2) const
    {
        std::string l1 = unfoldLineage(normalizeLineage(lin1));
        std::string l2 = unfoldLineage(normalizeLineage(asLin2));
        return l1 == l2;
    }

    bool PangoLineageHierarchy::isSuperlineage(const std::string &lin1, const std::string &ofLin2) const
    {
        std::string parent = unfoldLineage(normalizeLineage(lin1));
        std::string child = unfoldLineage(normalizeLineage(ofLin2));

        if (parent.empty() || child.empty())
            return false;
        return child.find(parent) != std::string::npos && child != parent;
    }

    bool PangoLineageHierarchy::isTotallyDifferent(const std::string &cand1, const std::string &cand2) const
    {
        std::string l1 = unfoldLineage(normalizeLineage(cand1));
        std::string l2 = unfoldLineage(normalizeLineage(cand2));

        if (l1.empty() || l2.empty())
            return true;
        return l1 != l2 && l1.find(l2) == std::string::npos && l2.find(l1) == std::string::npos;
    }

    std::string PangoLineageHierarchy::hierarchy(const std::string &lin1, const std::string &withLin2) const
    {
        std::string l1 = unfoldLineage(normalizeLineage(lin1));
        std::string l2 = unfoldLineage(normalizeLineage(withLin2));

        if (l1 == l2)
            return "equal";
        if (l1.find(l2) != std::string::npos)
            return "super-lineage";
        if (l2.find(l1) != std::string::npos)
            return "sub-lineage";
        return "different";
    }

    int PangoLineageHierarchy::hierarchyDistance(const std::string &lin1, const std::string &withLin2) const
    {
        std::string l1 = unfoldLineage(normalizeLineage(lin1));
        std::string l2 = unfoldLineage(normalizeLineage(withLin2));

        if (l1 == l2)
            return 0;
        if (l1.find(l2) != std::string::npos)
            return 2;
        if (l2.find(l1) != std::string::npos)
            return 1;
        return 3;
    }

    bool PangoLineageHierarchy::isMatchingCandidate(const std::string &candidateLineage, const std::string &trueLineage) const
    {
        std::string candidate = unfoldLineage(normalizeLineage(candidateLineage));
        std::string truth = unfoldLineage(normalizeLineage(trueLineage));

        if (candidate.empty() || truth.empty())
            return false;

        return candidate == truth ||
               (truth.find(candidate) != std::string::npos &&
                candidate != truth &&
                !truth.empty() && truth.back() == '*');
    }

    std::vector<std::string> PangoLineageHierarchy::filterSameHierarchyAsFirst(
        const std::vector<std::string> &candidateList) const
    {

        if (candidateList.empty())
            return {};

        std::vector<std::string> result;
        for (const auto &l : candidateList)
        {
            if (hierarchyDistance(candidateList[0], l) < 3)
            {
                result.push_back(l);
            }
        }
        return result;
    }

    std::vector<std::string> PangoLineageHierarchy::filterSameHierarchyAs(
        const std::vector<std::string> &candidateList,
        const std::string &asLineage) const
    {

        std::vector<std::string> result;
        for (const auto &l : candidateList)
        {
            if (hierarchyDistance(asLineage, l) < 3)
            {
                result.push_back(l);
            }
        }
        return result;
    }

    std::string PangoLineageHierarchy::farthestAncestorInList(
        const std::string &fromSubLineage,
        const std::vector<std::string> &lineageList) const
    {

        std::string ancestor = fromSubLineage;
        for (const auto &lin : lineageList)
        {
            if (isSuperlineage(lin, ancestor))
            {
                ancestor = lin;
            }
        }
        return ancestor;
    }

    // Environment Implementation
    Environment::Environment(const std::string &dataDirPath,
                             const std::vector<std::string> &ignoreLineage)
        : dataDirPath_(dataDirPath),
          xCharacterizationLoaded_(false)
    {

        loadData(ignoreLineage);
        ch_ = initCandidatesHierarchy(dataDirPath_ + "/alias_key.json");
    }

    // Загрузка Parquet в NamedMatrix
    void Environment::buildNamedMatrixFromParquet(const std::string &filename, NamedMatrix &target, bool asBoolean)
    {
        std::string fullPath = dataDirPath_ + "/" + filename;

        target = DataLoader::loadParquetToNamedMatrix(fullPath, asBoolean);
    }

    // Загрузка всех Parquet файлов
    void Environment::loadParquetFiles()
    {
        // 1. Загружаем c2lp_df ПЕРВЫМ — он содержит ВСЕ линии
        buildNamedMatrixFromParquet("change2lineage_probability", c2lpNamed_, false);

        // Извлекаем имена ВСЕХ линий из c2lp_df (все колонки, кроме последней "pos")
        lineageNames_.clear();
        lineageToIndex_.clear();

        for (size_t i = 0; i < c2lpNamed_.col_names.size() - 1; ++i)
        {
            std::string name = c2lpNamed_.col_names[i];
            std::transform(name.begin(), name.end(), name.begin(), ::toupper);
            lineageNames_.push_back(name);
            lineageToIndex_[name] = static_cast<int>(i);
        }


        // 2. Загружаем lc_df как булеву матрицу
        buildNamedMatrixFromParquet("lc_df", lcNamed_, true);

        // ВАЖНО: lc_df может содержать меньше линий, чем c2lp_df.
        // Дополняем lcNamed_ нулями для отсутствующих линий.
        int lcLineages = static_cast<int>(lcNamed_.col_names.size()) - 1;  // -1 для lc_pos
        int totalLineages = static_cast<int>(lineageNames_.size());
        
        if (lcLineages < totalLineages)
        {
            
            int nRows = lcNamed_.data.rows();
            
            // Новая матрица: строки = nRows, колонки = totalLineages + 1 (lc_pos)
            Eigen::MatrixXd newData = Eigen::MatrixXd::Zero(nRows, totalLineages + 1);
            std::vector<std::string> newColNames = lineageNames_;
            newColNames.push_back("lc_pos");
            
            // Копируем существующие данные из lc_df в правильные колонки
            for (int j = 0; j < lcLineages; ++j)
            {
                std::string colName = lcNamed_.col_names[j];
                std::transform(colName.begin(), colName.end(), colName.begin(), ::toupper);
                
                auto it = lineageToIndex_.find(colName);
                if (it != lineageToIndex_.end())
                {
                    // Копируем колонку в соответствующую позицию
                    newData.col(it->second) = lcNamed_.data.col(j);
                }
            }
            
            // Копируем колонку позиций (последняя колонка в lc_df)
            newData.col(totalLineages) = lcNamed_.data.col(lcLineages);
            
            // Заменяем данные
            lcNamed_.data = newData;
            lcNamed_.col_names = newColNames;
            
            // Обновляем индексы колонок
            lcNamed_.col_index.clear();
            for (size_t j = 0; j < newColNames.size(); ++j)
            {
                lcNamed_.col_index[newColNames[j]] = static_cast<int>(j);
            }
            
            // Индексы строк остаются без изменений (мутации те же)
        }
        else
        {
            // Если lc_df уже содержит все линии — просто обновляем имена
            lcNamed_.col_names.clear();
            for (size_t i = 0; i < lineageNames_.size(); ++i)
            {
                lcNamed_.col_names.push_back(lineageNames_[i]);
            }
            lcNamed_.col_names.push_back("lc_pos");
            
            lcNamed_.col_index.clear();
            for (size_t j = 0; j < lcNamed_.col_names.size(); ++j)
            {
                lcNamed_.col_index[lcNamed_.col_names[j]] = static_cast<int>(j);
            }
        }

        // 3. Загружаем cp_df (вектор)
        std::string cpPath = dataDirPath_ + "/change_probability.parquet";
        if (!fs::exists(cpPath))
        {
            cpPath = dataDirPath_ + "/change_probability.pickle";
        }
        cpDf_ = DataLoader::loadParquetToVector(cpPath, "probability", &cpDfIndex_);

        // 4. Загружаем lc_quality_df и дополняем нулями при необходимости
        buildNamedMatrixFromParquet("lc_quality_df", lcQualityNamed_, false);
        
        int qualityLineages = static_cast<int>(lcQualityNamed_.col_names.size());
        if (qualityLineages < totalLineages)
        {
            
            int nRows = lcQualityNamed_.data.rows();
            
            Eigen::MatrixXd newData = Eigen::MatrixXd::Zero(nRows, totalLineages);
            std::vector<std::string> newColNames = lineageNames_;
            
            // Копируем существующие данные
            for (int j = 0; j < qualityLineages; ++j)
            {
                std::string colName = lcQualityNamed_.col_names[j];
                std::transform(colName.begin(), colName.end(), colName.begin(), ::toupper);
                
                auto it = lineageToIndex_.find(colName);
                if (it != lineageToIndex_.end())
                {
                    newData.col(it->second) = lcQualityNamed_.data.col(j);
                }
            }
            
            lcQualityNamed_.data = newData;
            lcQualityNamed_.col_names = newColNames;
            
            lcQualityNamed_.col_index.clear();
            for (size_t j = 0; j < newColNames.size(); ++j)
            {
                lcQualityNamed_.col_index[newColNames[j]] = static_cast<int>(j);
            }
        }
        
    }

    // Построение lc2lp_df
    void Environment::computeLc2lpDf()
    {
        int nRows = static_cast<int>(lcNamed_.row_names.size());
        int nLineages = static_cast<int>(lineageNames_.size());

        // Создаём NamedMatrix для lc2lp
        lc2lpNamed_.data = Eigen::MatrixXd::Zero(nRows, nLineages);
        lc2lpNamed_.row_names = lcNamed_.row_names;
        lc2lpNamed_.col_names = lineageNames_;

        // Строим индекс для быстрого поиска по c2lp (строки)
        std::unordered_map<std::string, int> c2lpRowIndex;
        for (size_t i = 0; i < c2lpNamed_.row_names.size(); ++i)
        {
            c2lpRowIndex[c2lpNamed_.row_names[i]] = static_cast<int>(i);
        }
        
        // Строим индекс колонок c2lp
        std::unordered_map<std::string, int> c2lpColIndex;
        for (size_t j = 0; j < c2lpNamed_.col_names.size(); ++j)
        {
            c2lpColIndex[c2lpNamed_.col_names[j]] = static_cast<int>(j);
        }

        // Заполняем данные
        for (int i = 0; i < nRows; ++i)
        {
            const std::string &mutName = lcNamed_.row_names[i];
            auto it = c2lpRowIndex.find(mutName);

            if (it != c2lpRowIndex.end())
            {
                int c2lpRow = it->second;
                if (c2lpRow < c2lpNamed_.data.rows())
                {
                    for (int j = 0; j < nLineages; ++j)
                    {
                        const std::string &linName = lineageNames_[j];
                        auto colIt = c2lpColIndex.find(linName);
                        if (colIt != c2lpColIndex.end())
                        {
                            lc2lpNamed_.data(i, j) = c2lpNamed_.data(c2lpRow, colIt->second);
                        }
                    }
                }
            }
        }

        // Строим индексы для lc2lp
        for (size_t j = 0; j < lineageNames_.size(); ++j)
        {
            lc2lpNamed_.col_index[lineageNames_[j]] = static_cast<int>(j);
        }
        for (size_t i = 0; i < lc2lpNamed_.row_names.size(); ++i)
        {
            lc2lpNamed_.row_index[lc2lpNamed_.row_names[i]] = static_cast<int>(i);
        }
    }

    // Построение lc2p_df
    void Environment::computeLc2pDf()
    {
        const int nRows = static_cast<int>(lcNamed_.row_names.size());
        lc2pDf_ = Eigen::VectorXd::Zero(nRows);

        // Используем cpMap_ если уже построен, иначе строим временный
        if (cpMap_.empty())
        {
            buildCpMap();
        }

        int foundCount = 0;
        for (int i = 0; i < nRows; ++i)
        {
            const std::string &mutName = lcNamed_.row_names[i];
            auto it = cpMap_.find(mutName);
            if (it != cpMap_.end())
            {
                lc2pDf_(i) = it->second;
                ++foundCount;
            }
        }
    }

    // Построение множеств мутаций
    void Environment::buildMutationSets()
    {
        // lcMutations_ - характеристические мутации
        lcMutations_.clear();
        lcMutations_.reserve(lcNamed_.row_names.size());
        for (const auto &mutName : lcNamed_.row_names)
        {
            lcMutations_.insert(mutName);
        }

        // c2lpMutations_ - мутации с известной вероятностью перехода к линиям
        c2lpMutations_.clear();
        c2lpMutations_.reserve(c2lpNamed_.row_names.size());
        for (const auto &mutName : c2lpNamed_.row_names)
        {
            c2lpMutations_.insert(mutName);
        }

        // cpMutations_ - мутации с известной общей вероятностью
        cpMutations_.clear();
        cpMutations_.reserve(cpDfIndex_.size());
        for (const auto &mutName : cpDfIndex_)
        {
            cpMutations_.insert(mutName);
        }
    }

    // Загрузка данных
    void Environment::buildCpMap()
    {
        cpMap_.clear();
        cpMap_.reserve(cpDfIndex_.size());

        for (size_t i = 0; i < cpDfIndex_.size(); ++i)
        {
            cpMap_[cpDfIndex_[i]] = cpDf_(i);
        }
    }

    void Environment::loadData(const std::vector<std::string> &ignoreLineage)
    {
        loadParquetFiles();
        computeLc2lpDf();
        computeLc2pDf();
        buildCpMap();

        for (const auto &l : ignoreLineage)
        {
            std::string upperL = l;
            std::transform(upperL.begin(), upperL.end(), upperL.begin(), ::toupper);

            auto it = lineageToIndex_.find(upperL);
            if (it != lineageToIndex_.end())
            {
                removeLineages({upperL});
            }
        }

        // 4. Строим множества мутаций (после всех удалений)
        buildMutationSets();
    }

    // Удаление линий
    void Environment::removeLineages(const std::vector<std::string> &lineagesToRemove)
    {
        // Определяем индексы колонок для удаления
        std::unordered_set<int> colsToRemove;
        for (const auto &lineage : lineagesToRemove)
        {
            std::string upperLineage = lineage;
            std::transform(upperLineage.begin(), upperLineage.end(), upperLineage.begin(), ::toupper);
            auto it = lineageToIndex_.find(upperLineage);
            if (it != lineageToIndex_.end())
            {
                colsToRemove.insert(it->second);
            }
        }

        if (colsToRemove.empty())
            return;

        // Определяем индексы колонок для сохранения
        std::vector<int> colsToKeep;
        for (size_t j = 0; j < lineageNames_.size(); ++j)
        {
            if (colsToRemove.find(static_cast<int>(j)) == colsToRemove.end())
            {
                colsToKeep.push_back(static_cast<int>(j));
            }
        }

        int nNewLineages = static_cast<int>(colsToKeep.size());

        // Лямбда для фильтрации колонок в NamedMatrix
        auto filterColumns = [&](NamedMatrix &mat, bool hasPosColumn = false)
        {
            if (mat.data.cols() <= nNewLineages)
                return;

            int newCols = nNewLineages + (hasPosColumn ? 1 : 0);
            Eigen::MatrixXd newData(mat.data.rows(), newCols);
            std::vector<std::string> newColNames;

            for (size_t k = 0; k < colsToKeep.size(); ++k)
            {
                newData.col(static_cast<Eigen::Index>(k)) = mat.data.col(colsToKeep[k]);
                newColNames.push_back(mat.col_names[colsToKeep[k]]);
            }

            if (hasPosColumn)
            {
                newData.col(nNewLineages) = mat.data.col(mat.data.cols() - 1);
                newColNames.push_back(mat.col_names.back());
            }

            mat.data = newData;
            mat.col_names = newColNames;

            // Обновляем индексы колонок
            mat.col_index.clear();
            for (size_t i = 0; i < newColNames.size(); ++i)
            {
                mat.col_index[newColNames[i]] = static_cast<int>(i);
            }
        };

        // Применяем фильтрацию ко всем матрицам
        filterColumns(lcNamed_, true);         // lc_df имеет колонку позиций
        filterColumns(c2lpNamed_, true);       // c2lp_df имеет колонку позиций
        filterColumns(lc2lpNamed_, false);     // lc2lp_df только линии
        filterColumns(lcQualityNamed_, false); // quality только линии

        // Обновляем lineageNames_
        std::vector<std::string> newLineageNames;
        for (int idx : colsToKeep)
        {
            newLineageNames.push_back(lineageNames_[idx]);
        }
        lineageNames_ = newLineageNames;

        // Обновляем lineageToIndex_
        updateLineageMapping();

        buildMutationSets();
        buildCpMap();
        computeLc2pDf();
    }

    // Обновление отображения линий
    void Environment::updateLineageMapping()
    {
        lineageToIndex_.clear();
        for (size_t i = 0; i < lineageNames_.size(); ++i)
        {
            lineageToIndex_[lineageNames_[i]] = static_cast<int>(i);
        }
    }

    // copyWithExclusions
    Environment Environment::copyWithExclusions(const std::vector<std::string> &ignoreLineage) const
    {
        // Фильтруем только существующие линии
        std::vector<std::string> filteredIgnore;
        for (const auto &l : ignoreLineage)
        {
            std::string upperL = l;
            std::transform(upperL.begin(), upperL.end(), upperL.begin(), ::toupper);
            if (std::find(lineageNames_.begin(), lineageNames_.end(), upperL) != lineageNames_.end())
            {
                filteredIgnore.push_back(upperL);
            }
        }

        // Создаем копию
        Environment copy = *this;

        // Удаляем линии если нужно
        if (!filteredIgnore.empty())
        {
            copy.removeLineages(filteredIgnore);
        }

        copy.updateLineageMapping();
        copy.buildMutationSets();
        copy.buildCpMap();
        copy.computeLc2lpDf();
        copy.computeLc2pDf();

        // Копируем X-характеризацию
        copy.xCharacterization_ = this->xCharacterization_;
        copy.xCharacterizationLoaded_ = this->xCharacterizationLoaded_;

        return copy;
    }

    // getLineageIndex
    int Environment::getLineageIndex(const std::string &lineageName) const
    {
        std::string upperName = lineageName;
        std::transform(upperName.begin(), upperName.end(), upperName.begin(), ::toupper);

        auto it = lineageToIndex_.find(upperName);
        if (it != lineageToIndex_.end())
        {
            return it->second;
        }
        return -1;
    }

    // includedLineages
    std::vector<std::string> Environment::includedLineages() const
    {
        return lineageNames_;
    }

    // numberOfSequencesOfLineage
    int Environment::numberOfSequencesOfLineage(const std::string &lineageName) const
    {
        std::string upperName = lineageName;
        std::transform(upperName.begin(), upperName.end(), upperName.begin(), ::toupper);

        int colIdx = getLineageIndex(upperName);
        if (colIdx >= 0 && lcQualityNamed_.data.rows() > 0)
        {
            return static_cast<int>(lcQualityNamed_.data(0, colIdx));
        }
        return 0;
    }

    // changeProbability
    double Environment::changeProbability(const std::string &change) const
    {
        auto it = cpMutations_.find(change);
        if (it != cpMutations_.end())
        {
            auto cpIt = std::find(cpDfIndex_.begin(), cpDfIndex_.end(), change);
            if (cpIt != cpDfIndex_.end())
            {
                int idx = static_cast<int>(std::distance(cpDfIndex_.begin(), cpIt));
                if (idx < cpDf_.size())
                {
                    return cpDf_(idx);
                }
            }
        }
        return 0.0;
    }

    // sequenceNucMutations2df (static)
    std::vector<std::pair<int, std::string>> Environment::sequenceNucMutations2df(
        const std::vector<int> &sequenceChanges)
    {

        std::vector<std::pair<int, std::string>> result;
        for (int pos : sequenceChanges)
        {
            result.emplace_back(pos, std::to_string(pos) + "_" + std::to_string(pos));
        }
        return result;
    }

    // getMutationPosition (static)
    int Environment::getMutationPosition(const std::string &mutationName)
    {
        size_t underscorePos = mutationName.find('_');
        std::string posStr = (underscorePos != std::string::npos)
                                 ? mutationName.substr(0, underscorePos)
                                 : mutationName;
        return std::stoi(posStr);
    }

    // isCharacteristicMutation
    bool Environment::isCharacteristicMutation(const std::string &mutationName) const
    {
        return lcMutations_.find(mutationName) != lcMutations_.end();
    }

    // makeMergedDf
    MergedData Environment::makeMergedDf(
        const std::vector<std::pair<int, std::string>> &seqDf) const
    {

        std::unordered_set<std::string> targetMutations;
        std::unordered_map<std::string, int> targetMutationPositions;
        for (const auto &[pos, change] : seqDf)
        {
            targetMutations.insert(change);
            targetMutationPositions[change] = pos;
        }

        std::vector<std::string> targetAndNotLcMutations;
        for (const auto &mutName : targetMutations)
        {
            if (lcMutations_.find(mutName) == lcMutations_.end())
            {
                targetAndNotLcMutations.push_back(mutName);
            }
        }

        int nLcRows = static_cast<int>(lcNamed_.row_names.size());
        int nNewRows = static_cast<int>(targetAndNotLcMutations.size());
        int nLineages = static_cast<int>(lineageNames_.size());

        std::vector<MatrixRow> allRows;

        // Добавляем строки из lc_df
        for (int i = 0; i < nLcRows; ++i)
        {
            MatrixRow row;
            row.mutationName = lcNamed_.row_names[i];
            row.position = static_cast<int>(lcNamed_.data(i, nLineages));
            row.originalIndex = i;
            row.values = Eigen::VectorXd(nLineages);
            for (int j = 0; j < nLineages; ++j)
            {
                row.values(j) = lcNamed_.data(i, j);
            }
            row.seqChange = 0.0;
            allRows.push_back(row);
        }

        // Добавляем новые мутации
        for (int k = 0; k < nNewRows; ++k)
        {
            const std::string &mutName = targetAndNotLcMutations[k];
            MatrixRow row;
            row.mutationName = mutName;
            row.position = targetMutationPositions[mutName];
            row.originalIndex = nLcRows + k;
            row.values = Eigen::VectorXd::Zero(nLineages);
            row.seqChange = 0.0;
            allRows.push_back(row);
        }

        // Устанавливаем seq_change
        for (auto &row : allRows)
        {
            if (targetMutations.find(row.mutationName) != targetMutations.end())
            {
                row.seqChange = 1.0;
            }
        }

        // Сортируем
        allRows = sortMatrixRows(allRows);

        // Создаём результат как unique_ptr
        auto result = std::make_unique<NamedMatrix>();

        const int nTotalRows = static_cast<int>(allRows.size());

        result->data = Eigen::MatrixXd(nTotalRows, nLineages + 2);
        result->row_names.reserve(nTotalRows);

        for (int i = 0; i < nTotalRows; ++i)
        {
            const auto &row = allRows[i];
            result->row_names.push_back(row.mutationName);
            // result->positions_[i] = row.position;

            // Заполняем данные линий
            for (int j = 0; j < nLineages; ++j)
            {
                result->data(i, j) = row.values(j);
            }
            result->data(i, nLineages) = static_cast<double>(row.position);
            result->data(i, nLineages + 1) = row.seqChange;
        }

        // Копируем имена колонок
        result->col_names = lineageNames_;
        result->col_names.push_back("merg_pos");
        result->col_names.push_back("seq_change");

        // Строим индексы
        for (size_t j = 0; j < result->col_names.size(); ++j)
        {
            result->col_index[result->col_names[j]] = static_cast<int>(j);
        }
        for (size_t i = 0; i < result->row_names.size(); ++i)
        {
            result->row_index[result->row_names[i]] = static_cast<int>(i);
        }

        return MergedData(std::move(result));
    }

    // probabilities
    ProbabilityData Environment::probabilities(const std::vector<std::pair<int, std::string>> &seqDf) const
    {
        // Шаг 1: Подготовка множеств мутаций
        std::unordered_set<std::string> targetMutations;
        std::unordered_map<std::string, int> targetMutationPositions;

        for (const auto &[pos, change] : seqDf)
        {
            targetMutations.insert(change);
            targetMutationPositions[change] = pos;
        }

        // Классифицируем мутации таргета
        std::vector<std::string> targetNotLcC2lpUnknown;
        std::vector<std::string> targetNotLcC2lpKnown;

        for (const auto &mutName : targetMutations)
        {
            const bool inLc = (lcMutations_.find(mutName) != lcMutations_.end());
            const bool inC2lp = (c2lpMutations_.find(mutName) != c2lpMutations_.end());

            if (!inLc)
            {
                if (inC2lp)
                {
                    targetNotLcC2lpKnown.push_back(mutName);
                }
                else
                {
                    targetNotLcC2lpUnknown.push_back(mutName);
                }
            }
        }
        

        // Шаг 2: Построение объединённого списка строк
        const int nLc2lpRows = static_cast<int>(lc2lpNamed_.row_names.size());
        const int nKnownRows = static_cast<int>(targetNotLcC2lpKnown.size());
        const int nUnknownRows = static_cast<int>(targetNotLcC2lpUnknown.size());
        const int nTotalRows = nLc2lpRows + nKnownRows + nUnknownRows;
        const int nLineages = static_cast<int>(lineageNames_.size());

        std::vector<MatrixRow> allRows;
        allRows.reserve(nTotalRows);

        // 2.1: Характеристические мутации (из lc2lp_df)
        for (int i = 0; i < nLc2lpRows; ++i)
        {
            MatrixRow row;
            row.mutationName = lc2lpNamed_.row_names[i];
            row.originalIndex = static_cast<int>(allRows.size());

            // Позиция из lc_df
            auto posIt = std::find(lcNamed_.row_names.begin(),
                                   lcNamed_.row_names.end(),
                                   row.mutationName);
            if (posIt != lcNamed_.row_names.end())
            {
                const int idx = static_cast<int>(std::distance(lcNamed_.row_names.begin(), posIt));
                row.position = static_cast<int>(lcNamed_.data(idx, nLineages));
            }
            else
            {
                row.position = 0;
            }

            // Вероятности линий из lc2lp_df
            row.values = lc2lpNamed_.data.row(i);
            row.seqChange = (targetMutations.find(row.mutationName) != targetMutations.end()) ? 1.0 : 0.0;

            allRows.push_back(std::move(row));
        }

        // 2.2: Известные мутации таргета (есть в c2lp_df)
        for (const auto &mutName : targetNotLcC2lpKnown)
        {
            MatrixRow row;
            row.mutationName = mutName;
            row.originalIndex = static_cast<int>(allRows.size());
            row.position = targetMutationPositions[mutName];

            // Берём вероятности из c2lp_df
            auto it = c2lpNamed_.row_index.find(mutName);
            if (it != c2lpNamed_.row_index.end())
            {
                const int idx = it->second;
                row.values = c2lpNamed_.data.row(idx).head(nLineages);
            }
            else
            {
                row.values = Eigen::VectorXd::Zero(nLineages);
            }

            row.seqChange = 1.0; // Это мутация таргета
            allRows.push_back(std::move(row));
        }

        // 2.3: Неизвестные мутации таргета (нет в c2lp_df)
        for (const auto &mutName : targetNotLcC2lpKnown)
        {
            MatrixRow row;
            row.mutationName = mutName;
            row.originalIndex = static_cast<int>(allRows.size());
            row.position = targetMutationPositions[mutName];
            
            row.values = Eigen::VectorXd::Zero(nLineages);
            
            auto it = c2lpNamed_.row_index.find(mutName);
            if (it != c2lpNamed_.row_index.end())
            {
                int c2lpRow = it->second;
                // Копируем с учётом порядка колонок
                for (int j = 0; j < nLineages; ++j)
                {
                    const std::string &linName = lineageNames_[j];
                    int c2lpCol = c2lpNamed_.getColIndex(linName);
                    if (c2lpCol >= 0)
                    {
                        row.values(j) = c2lpNamed_.data(c2lpRow, c2lpCol);
                    }
                }
            }
            
            row.seqChange = 1.0;
            allRows.push_back(std::move(row));
        }

        // Шаг 3: Сортировка
        allRows = sortMatrixRows(allRows);

        // Шаг 4: Формирование результата
        ProbabilityData result;
        result.pMergedDf = std::make_unique<NamedMatrix>();
        result.pMergedDf->data = Eigen::MatrixXd(nTotalRows, nLineages + 2);
        result.pMergedDf->row_names.reserve(nTotalRows);
        result.positions.reserve(nTotalRows);
        result.changeProbabilities.resize(nTotalRows);

        for (int i = 0; i < nTotalRows; ++i)
        {
            const auto &row = allRows[i];
            result.pMergedDf->row_names.push_back(row.mutationName);
            result.positions.push_back(row.position);

            // Заполняем вероятности линий
            for (int j = 0; j < nLineages; ++j)
            {
                result.pMergedDf->data(i, j) = row.values(j);
            }
            result.pMergedDf->data(i, nLineages) = static_cast<double>(row.position);
            result.pMergedDf->data(i, nLineages + 1) = row.seqChange;

            // Быстрый поиск change_probability через cpMap_
            auto cpIt = cpMap_.find(row.mutationName);
            result.changeProbabilities(i) = (cpIt != cpMap_.end()) ? cpIt->second : 0.0;
        }

        // Копируем имена колонок
        result.pMergedDf->col_names = lineageNames_;
        result.pMergedDf->col_names.push_back("merg_pos");
        result.pMergedDf->col_names.push_back("seq_change");

        // Строим индексы
        for (size_t j = 0; j < result.pMergedDf->col_names.size(); ++j)
        {
            result.pMergedDf->col_index[result.pMergedDf->col_names[j]] = static_cast<int>(j);
        }
        for (size_t i = 0; i < result.pMergedDf->row_names.size(); ++i)
        {
            result.pMergedDf->row_index[result.pMergedDf->row_names[i]] = static_cast<int>(i);
        }

        return result;
    }

    // sortMatrixRows
    std::vector<MatrixRow> Environment::sortMatrixRows(const std::vector<MatrixRow> &rows) const
    {
        std::vector<MatrixRow> sorted = rows;

        // Сортировка по имени мутации
        std::sort(sorted.begin(), sorted.end(),
                  [](const MatrixRow &a, const MatrixRow &b)
                  {
                      return a.mutationName < b.mutationName;
                  });

        // Стабильная сортировка по позиции
        std::stable_sort(sorted.begin(), sorted.end(),
                         [](const MatrixRow &a, const MatrixRow &b)
                         {
                             return a.position < b.position;
                         });

        return sorted;
    }

    // xCharacterizingNucMutations
    std::vector<std::string> Environment::xCharacterizingNucMutations(const std::string &xLineageName)
    {
        // Ленивая загрузка при первом обращении
        if (!xCharacterizationLoaded_)
        {
            loadXCharacterization();
        }

        if (xCharacterization_.data.rows() == 0 || xCharacterization_.data.cols() == 0)
        {
            throw std::runtime_error(
                "Characterization for recombinant lineages not available in the current environment: " +
                dataDirPath_);
        }

        // Приводим имя линии к верхнему регистру
        std::string upperName = xLineageName;
        std::transform(upperName.begin(), upperName.end(), upperName.begin(), ::toupper);

        // Ищем колонку с X-линией
        auto colIt = xCharacterization_.col_index.find(upperName);
        if (colIt == xCharacterization_.col_index.end())
        {
            for (const auto &[name, idx] : xCharacterization_.col_index)
            {
                std::string upperColName = name;
                std::transform(upperColName.begin(), upperColName.end(), upperColName.begin(), ::toupper);
                if (upperColName == upperName)
                {
                    colIt = xCharacterization_.col_index.find(name);
                    break;
                }
            }
        }

        if (colIt == xCharacterization_.col_index.end())
        {
            throw std::out_of_range(
                "Lineage characterization for " + xLineageName +
                " is not available in the environment " + dataDirPath_);
        }

        const int colIdx = colIt->second;

        // Собираем мутации, характерные для этой X-линии
        std::vector<std::string> result;
        for (int i = 0; i < xCharacterization_.data.rows(); ++i)
        {
            if (xCharacterization_.data(i, colIdx) > 0.5)
            {
                if (i < static_cast<int>(xCharacterization_.row_names.size()))
                {
                    result.push_back(xCharacterization_.row_names[i]);
                }
            }
        }

        return result;
    }

    // Загрузка X characterization
    void Environment::loadXCharacterization()
    {
        if (xCharacterizationLoaded_)
        {
            return;
        }

        std::string parquetPath = dataDirPath_ + "/lc_df_with_X.parquet";
        std::string picklePath = dataDirPath_ + "/lc_df_with_X.pickle";

        // Проверяем существование файлов
        if (!fs::exists(parquetPath) && !fs::exists(picklePath))
        {
            xCharacterizationLoaded_ = true;
            xCharacterization_ = NamedMatrix();
            return;
        }

        try
        {
            std::vector<std::string> columns, indices;
            Eigen::MatrixXd xlcDf;

            if (fs::exists(parquetPath))
            {
                xlcDf = DataLoader::loadParquetToBooleanMatrix(parquetPath, &columns, &indices);
            }
            else
            {
                throw std::runtime_error("Pickle files not supported. Please convert to Parquet.");
            }

            // Фильтруем только X-колонки
            std::vector<int> xColIndices;
            std::vector<std::string> xColNames;

            for (size_t i = 0; i < columns.size(); ++i)
            {
                if (!columns[i].empty())
                {
                    char firstChar = static_cast<char>(std::toupper(columns[i][0]));
                    if (firstChar == 'X')
                    {
                        xColIndices.push_back(static_cast<int>(i));
                        xColNames.push_back(columns[i]);
                    }
                }
            }

            if (xColIndices.empty())
            {
                xCharacterization_ = NamedMatrix();
            }
            else
            {
                // Создаём матрицу только с X-колонками
                xCharacterization_.data = Eigen::MatrixXd(xlcDf.rows(), xColIndices.size());
                xCharacterization_.row_names = indices;
                xCharacterization_.col_names = xColNames;

                for (size_t j = 0; j < xColIndices.size(); ++j)
                {
                    xCharacterization_.data.col(static_cast<Eigen::Index>(j)) =
                        xlcDf.col(xColIndices[j]);
                }

                // Строим индексы для быстрого доступа
                for (size_t i = 0; i < xCharacterization_.col_names.size(); ++i)
                {
                    // Приводим к верхнему регистру для единообразия
                    std::string upperName = xCharacterization_.col_names[i];
                    std::transform(upperName.begin(), upperName.end(), upperName.begin(), ::toupper);
                    xCharacterization_.col_index[upperName] = static_cast<int>(i);
                }
                for (size_t i = 0; i < xCharacterization_.row_names.size(); ++i)
                {
                    xCharacterization_.row_index[xCharacterization_.row_names[i]] = static_cast<int>(i);
                }
            }
        }
        catch (const std::exception &e)
        {
            xCharacterization_ = NamedMatrix();
        }

        xCharacterizationLoaded_ = true; // Помечаем, что попытка загрузки была
    }

    // initCandidatesHierarchy
    std::shared_ptr<CandidatesHierarchy> Environment::initCandidatesHierarchy(const std::string &path)
    {
        try
        {
            std::ifstream file(path);
            if (!file.is_open())
            {
                return std::make_shared<PangoLineageHierarchy>(
                    dataDirPath_ + "/alias_key.json", this);
            }

            nlohmann::json instructions;
            file >> instructions;

            if (instructions.contains("class_name") && instructions.contains("arguments"))
            {
                auto ch = CandidatesHierarchyFactory::create(
                    instructions["class_name"],
                    instructions["arguments"],
                    this);
                if (ch)
                    return ch;
            }

            return std::make_shared<PangoLineageHierarchy>(
                dataDirPath_ + "/alias_key.json", this);
        }
        catch (const std::exception &e)
        {
            return std::make_shared<PangoLineageHierarchy>(
                dataDirPath_ + "/alias_key.json", this);
        }
    }


    // embedCandidatesHierarchy
    void Environment::embedCandidatesHierarchy(std::shared_ptr<CandidatesHierarchy> hierarchy)
    {
        ch_ = hierarchy;
    }


    // approximateMemoryUsageBytes
    size_t Environment::approximateMemoryUsageBytes(bool prettyPrint) const
    {
        size_t total = 0;

        total += lcNamed_.data.size() * sizeof(double);
        total += c2lpNamed_.data.size() * sizeof(double);
        total += cpDf_.size() * sizeof(double);
        total += lcQualityNamed_.data.size() * sizeof(double);
        total += lc2lpNamed_.data.size() * sizeof(double);
        total += lc2pDf_.size() * sizeof(double);

        if (xCharacterization_.data.size() > 0)
        {
            total += xCharacterization_.data.size() * sizeof(double);
        }

        if (prettyPrint)
        {
            const char *units[] = {"Bytes", "KB", "MB", "GB", "TB"};
            int unitIdx = 0;
            double size = static_cast<double>(total);
            while (size >= 1024.0 && unitIdx < 4)
            {
                size /= 1024.0;
                unitIdx++;
            }
        }

        return total;
    }

} // namespace recombinhunt