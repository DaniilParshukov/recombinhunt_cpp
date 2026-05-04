#ifndef RECOMBINHUNT_ENVIRONMENT_H
#define RECOMBINHUNT_ENVIRONMENT_H

#include "recombinhunt/types.hpp"
#include <string>
#include <vector>
#include <unordered_map>
#include <unordered_set>
#include <memory>
#include <optional>
#include <functional>
#include <algorithm>
#include <Eigen/Dense>
#include <nlohmann/json.hpp>

namespace recombinhunt
{

    using json = nlohmann::json;

    class Environment;

    struct ProbabilityData {
        std::unique_ptr<NamedMatrix> pMergedDf;
        Eigen::VectorXd changeProbabilities;
        std::vector<int> positions;
    };

    struct MergedData {
        std::unique_ptr<NamedMatrix> matrix;
        
        MergedData() = default;
        MergedData(std::unique_ptr<NamedMatrix> m) : matrix(std::move(m)) {}
        
        Eigen::MatrixXd& data() { return matrix->data; }
        const Eigen::MatrixXd& data() const { return matrix->data; }
        std::vector<std::string>& rowNames() { return matrix->row_names; }
        const std::vector<std::string>& rowNames() const { return matrix->row_names; }
        std::vector<int>& positions() { return positions_; }
        const std::vector<int>& positions() const { return positions_; }
        
    private:
        std::vector<int> positions_;
    };

    /**
     * Иерархия кандидатов - базовый класс для работы с филогенетическими отношениями
     */
    class CandidatesHierarchy
    {
    public:
        virtual ~CandidatesHierarchy() = default;

        virtual bool isTotallyDifferent(const std::string &cand1, const std::string &cand2) const = 0;

        virtual std::vector<std::string> filterSameHierarchyAsFirst(
            const std::vector<std::string> &candidateList) const = 0;

        virtual std::vector<std::string> filterSameHierarchyAs(
            const std::vector<std::string> &candidateList,
            const std::string &asLineage) const = 0;

        virtual std::string farthestAncestorInList(
            const std::string &fromSubLineage,
            const std::vector<std::string> &lineageList) const = 0;

        virtual bool isSublineage(const std::string &lin1, const std::string &ofLin2) const = 0;
        virtual bool isSameLineage(const std::string &lin1, const std::string &asLin2) const = 0;
        virtual bool isSuperlineage(const std::string &lin1, const std::string &ofLin2) const = 0;
        virtual std::string hierarchy(const std::string &lin1, const std::string &withLin2) const = 0;
        virtual int hierarchyDistance(const std::string &lin1, const std::string &withLin2) const = 0;
        virtual bool isMatchingCandidate(const std::string &candidateLineage,
                                         const std::string &trueLineage) const = 0;
    };

    /**
     * Фабрика для динамического создания классов иерархии
     */
    class CandidatesHierarchyFactory
    {
    public:
        using CreatorFunc = std::function<std::shared_ptr<CandidatesHierarchy>(
            const json &args, Environment *env)>;

        static std::shared_ptr<CandidatesHierarchy> create(
            const std::string &className,
            const json &args,
            Environment *env);

        static void registerCreator(const std::string &className, CreatorFunc creator);

    private:
        static std::unordered_map<std::string, CreatorFunc> &getCreators();
    };

    /**
     * Реализация иерархии для PANGO линий
     */
    class PangoLineageHierarchy : public CandidatesHierarchy
    {
    public:
        explicit PangoLineageHierarchy(const std::string &aliasKeyFilePath,
                                       Environment *environment = nullptr);

        bool isTotallyDifferent(const std::string &cand1, const std::string &cand2) const override;

        std::vector<std::string> filterSameHierarchyAsFirst(
            const std::vector<std::string> &candidateList) const override;

        std::vector<std::string> filterSameHierarchyAs(
            const std::vector<std::string> &candidateList,
            const std::string &asLineage) const override;

        std::string farthestAncestorInList(
            const std::string &fromSubLineage,
            const std::vector<std::string> &lineageList) const override;

        bool isSublineage(const std::string &lin1, const std::string &ofLin2) const override;
        bool isSameLineage(const std::string &lin1, const std::string &asLin2) const override;
        bool isSuperlineage(const std::string &lin1, const std::string &ofLin2) const override;
        std::string hierarchy(const std::string &lin1, const std::string &withLin2) const override;
        int hierarchyDistance(const std::string &lin1, const std::string &withLin2) const override;
        bool isMatchingCandidate(const std::string &candidateLineage,
                                 const std::string &trueLineage) const override;

        std::string unfoldLineage(const std::string &lineage) const;

    private:
        std::unordered_map<std::string, std::vector<std::string>> aliasKey_;
        std::unordered_map<std::string, std::vector<std::string>> invertedAliasKey_;
        Environment *environment_;

        void buildInvertedMapping();
        std::string normalizeLineage(const std::string &lineage) const;
        std::pair<std::string, std::string> splitPrefixPostfix(const std::string &lineage) const;
        std::string selectFromAliasList(const std::string &prefix,
                                        const std::vector<std::string> &candidates) const;
    };

    /**
     * Структура для хранения строки с метаданными
     */
    struct MatrixRow
    {
        std::string mutationName; // индекс (название мутации)
        int position;             // genomic position
        int originalIndex;        // исходный порядок для стабильной сортировки
        Eigen::VectorXd values;   // значения для линий
        double seqChange;         // 1.0 если это мутация из целевой последовательности

        MatrixRow() : position(0), originalIndex(0), seqChange(0.0) {}
    };

    /**
     * Основной класс Environment
     */
    class Environment
    {
    public:
        Environment(const std::string &dataDirPath, const std::vector<std::string> &ignoreLineage = {});
        Environment(const Environment &other) = default;
        Environment &operator=(const Environment &other) = default;
        Environment(Environment &&other) = default;
        Environment &operator=(Environment &&other) = default;

        Environment copyWithExclusions(const std::vector<std::string> &ignoreLineage) const;
        void embedCandidatesHierarchy(std::shared_ptr<CandidatesHierarchy> hierarchy);


        static std::vector<std::pair<int, std::string>> sequenceNucMutations2df(
            const std::vector<int> &sequenceChanges);

        ProbabilityData probabilities(const std::vector<std::pair<int, std::string>> &seqDf) const;
        MergedData makeMergedDf(const std::vector<std::pair<int, std::string>> &seqDf) const;

        double changeProbability(const std::string &change) const;
        std::vector<std::string> includedLineages() const;
        int numberOfSequencesOfLineage(const std::string &lineageName) const;

        // возвращает названия мутаций
        std::vector<std::string> xCharacterizingNucMutations(const std::string &xLineageName);

        std::shared_ptr<CandidatesHierarchy> getLineageHierarchy() const { return ch_; }

        // Основной интерфейс через NamedMatrix
        const NamedMatrix &getLcNamedMatrix() const { return lcNamed_; }
        const NamedMatrix &getC2lpNamedMatrix() const { return c2lpNamed_; }
        const NamedMatrix &getLc2lpNamedMatrix() const { return lc2lpNamed_; }
        const NamedMatrix &getLcQualityNamedMatrix() const { return lcQualityNamed_; }

        // Доступ к метаданным
        const std::vector<std::string> &getLcDfIndex() const { return lcNamed_.row_names; }
        const std::vector<std::string> &getC2lpDfIndex() const { return c2lpNamed_.row_names; }
        const std::vector<std::string> &getCpDfIndex() const { return cpDfIndex_; }

        // Доступ к отображениям
        const std::unordered_map<std::string, int> &getLineageToIndex() const { return lineageToIndex_; }
        const std::vector<std::string> &getLineageNames() const { return lineageNames_; }

        // Множества для быстрого поиска
        const std::unordered_set<std::string> &getLcMutations() const { return lcMutations_; }
        const std::unordered_set<std::string> &getC2lpMutations() const { return c2lpMutations_; }
        const std::unordered_set<std::string> &getCpMutations() const { return cpMutations_; }

        // Утилиты
        bool isCharacteristicMutation(const std::string &mutationName) const;
        static int getMutationPosition(const std::string &mutationName);
        int getLineageIndex(const std::string &lineageName) const;

        size_t approximateMemoryUsageBytes(bool prettyPrint = true) const;

    private:
        std::string dataDirPath_;

        NamedMatrix lcNamed_;        // lineage characterization с метаданными
        NamedMatrix c2lpNamed_;      // change to lineage probability с метаданными
        NamedMatrix lc2lpNamed_;     // подмножество c2lp_df по индексам lc_df
        NamedMatrix lcQualityNamed_; // quality metrics с метаданными

        // Вероятности
        Eigen::VectorXd cpDf_;
        std::vector<std::string> cpDfIndex_;
        Eigen::VectorXd lc2pDf_;

        // Множества для быстрого поиска
        std::unordered_set<std::string> lcMutations_;
        std::unordered_set<std::string> c2lpMutations_;
        std::unordered_set<std::string> cpMutations_;

        // Отображение имен линий в индексы
        std::unordered_map<std::string, int> lineageToIndex_;
        std::vector<std::string> lineageNames_;

        // Данные о рекомбинантных линиях X
        NamedMatrix xCharacterization_;
        bool xCharacterizationLoaded_ = false;

        // Иерархия кандидатов
        std::shared_ptr<CandidatesHierarchy> ch_;

        // быстрый мэппинг mutation_name -> probability
        std::unordered_map<std::string, double> cpMap_;

        // Вызвать при загрузке данных
        void buildCpMap();

        // Вспомогательные методы
        void loadData(const std::vector<std::string> &ignoreLineage);
        void loadParquetFiles();
        void buildNamedMatrixFromParquet(const std::string &filename, NamedMatrix &target, bool asBoolean = false);
        void computeLc2lpDf();
        void computeLc2pDf();
        void buildMutationSets();
        void buildLineageMapping();
        void removeLineages(const std::vector<std::string> &lineagesToRemove);
        void loadXCharacterization();

        std::shared_ptr<CandidatesHierarchy> initCandidatesHierarchy(const std::string &path);

        // Вспомогательные методы
        std::vector<MatrixRow> sortMatrixRows(const std::vector<MatrixRow> &rows) const;

        // Обновление отображений после изменений
        void updateLineageMapping();
    };

} // namespace recombinhunt

#endif // RECOMBINHUNT_ENVIRONMENT_H