# 实验脚本

从项目根目录用 `python -m evaluation.experiments.<分类>.<脚本名>` 运行。各脚本沿用实验时的输入和输出目录。

| 脚本 | 输入 | 产物 |
|---|---|---|
| `retrieval.sample_manifest` | 原问题表和标注 | 50,000 题样本清单 |
| `retrieval.benchmark` | 原问题表和本地构建 | 稠密 BM25 与精确剪枝的逐位、耗时对照 |
| `retrieval.scale` | 固定样本和 MiniLM 权重 | BM25、向量、融合候选及召回对照 |
| `retrieval.semantic_supplement` | 本地构建和 MiniLM 向量 | 追加语义近邻及候选召回指标 |
| `clustering.threshold_sweep`、`clustering.threshold_refine` | 首轮 `outputs/local` 的构建结果 | 阈值及补充区间的扫描结果 |
| `clustering.sql_cleaning`、`clustering.scoring_comparison` | 首轮构建、阈值扫描和 SQL 清洗版构建 | 清洗、阈值与词法评分的对照 |
| `clustering.compare_runs`、`clustering.report` | 固定样本的本地、集群和模型复核结果 | 对照 JSON 和 Markdown 报告 |
| `clustering.scale` | 固定候选和公开 PostLinks 样本 | 词法与监督判重、连通分量与正负证据聚类对照 |
| `clustering.fusion`、`clustering.refinements` | 本地候选、语义向量和标注 | 融合权重、局部重分组及评分对照 |
| `pairs.boundary_scores` | 本地构建、标注和双题编码器 | 阈值附近的双题评分实验 |

早期阈值脚本的对照断言依赖当时的分词特征和构建产物。当前清洗器已经演进，新构建应按其候选分数重新评估。历史指标见 [阈值扫描](../../docs/experiments/threshold-experiment/findings.md) 和 [SQL 清洗复验](../../docs/experiments/sql-cleaning/findings.md)。集群复现实验见 [集群说明](../../cluster/README.md)。

BM25 两种样本规模的指标和复跑命令见 [5,000 与 50,000 题对照](../../docs/experiments/fundamental-50000/scale-comparison.md)。依赖和数据准备见 [50,000 题实验报告](../../docs/experiments/fundamental-50000/findings.md)。
