# BM25 优化的 50,000 题实测

在原实验使用的 50,000 题上运行。问题 Parquet 和重建的排序 ID 清单 SHA-256 各自匹配原实验记录。原留出集包含 45 个正对和 55 个负对，Recall@10 按有已知正例的 21 个查询宏平均。另用同批题里的 27 个社区正对单独衡量召回。候选覆盖按无向正对计算，任一查询方向排进前 100 即计命中。

## 检索

| 每题最多 100 个候选 | 原留出集候选覆盖 | 原留出集 Recall@10 | 社区正例候选覆盖 | 社区正例 Recall@10 |
|---|---:|---:|---:|---:|
| 原 BM25 | 41/45 | 30.16% | 14/27 | 16.40% |
| 回退前重排 | 41/45 | 45.32% | 14/27 | 18.00% |
| 通用词法重排 | 41/45 | 60.00% | 14/27 | 18.00% |

候选采用原 BM25 评分和稀疏倒排检索。重排使用标题和正文的 TF-IDF、按全库频率加权的标签重合、候选内标题词和双词短语的区分度，以及原 BM25 名次。

| 原留出集直接判重 | 精确率 | 召回率 | F1 | 对 / 错 / 漏 |
|---|---:|---:|---:|---:|
| 原分支 BM25 + 加权词法 | 80.00% | 88.89% | 84.21% | 40 / 10 / 5 |
| 回退前 BM25 + 重排分数 | 80.00% | 88.89% | 84.21% | 40 / 10 / 5 |
| 通用词法重排分数 | 80.00% | 88.89% | 84.21% | 40 / 10 / 5 |

## 回退范围

移除了手写冲突降权、规范问题归组和依赖意图短语及报错模式的分字段实验。此前三组冲突规则在 4,999,598 条有向候选中触发 0 次，规范归组匹配了 127 题，独立社区正对合对 0/27。现在 `bm25-build` 产出检索和题对指标，原有 Spark `build` 入口负责成簇。 [原分支成簇结果](../fundamental-50000/scale-comparison.md#判重和成簇)

## 耗时

使用同一份原 BM25 查询矩阵和倒排表，在同一进程内依次运行稠密和稀疏 Top-100。检索阶段用时从 85.67 秒降到 61.33 秒，500 万个排名位置完全一致。

回退后重建 50,000 题检索结果耗时 148.82 秒，其中建索引 39.21 秒、候选检索 62.10 秒、重排 43.54 秒。端到端时间涵盖输入与输出，BM25 构建的范围为检索。

## 完全链接、成对排序与分块剪枝

**完全链接。** 两个簇只有在所有跨簇题对分数达到阈值时合并。BM25 候选提出合并，缺失分数按需计算与缓存。同一对称词法评分及开发集阈值下，连通分量将 49,782 题并在一簇，留出集合对 45 对、误合并 55 对。无补分上限的完全链接将最大簇压到 47 题，合对 23 对、误合并 1 对、漏掉 22 对，F1 为 66.67%，社区正例合对 3/27。Numba 版评分及聚类合计 101.36 秒，按需计算了 6,432,520 次额外题对分数。复算最终簇内的 123,369 个题对，最低分也达到合并阈值。

采用 25,000 次补分预算的另一次 SciPy 构建中，最大簇为 37 题，留出集合对 24 对、误合并 1 对、漏掉 21 对，F1 为 68.57%，社区正例合对 3/27。预算用尽后共暂缓 440,353 次合并提议，该轮评分及聚类合计 75.33 秒，特征构建另用 22.14 秒。

**已移除的成对学习排序。** 训练只取同一个 BM25 查询中同时出现的已标注开发正例和负例。原开发标签仍待组员独立复核，只有 2 个查询能形成正负偏好，共 4 条。学习排序在原留出集和社区集的 Recall@10 分别为 4.37% 和 6.00%，通用重排分别为 60.00% 和 18.00%。运行入口及训练实现已移除。历史 `rank-review.json` 有 240 个待复核候选，已排除两套测试集的问题 ID，`duplicate` 为空。

**精确分块剪枝。** 使用 128 个文档一块的分数上界跳过无法进入 Top-100 的块。预热后同进程实测用时从 SciPy 的 61.35 秒降至 Numba 的 36.52 秒，500 万个排名位置完全一致。跳过的倒排贡献占 2.83%，耗时差包含执行后端的差异。这轮性能实测覆盖 50,000 题。剪枝已并入默认 BM25 检索，Numba 随 `requirements-bm25.txt` 安装。

收拢后重新构建 50,000 题。候选和重排的各 500 万个位置与清理前逐位一致，默认配置检索耗时 35.53 秒，原留出集和社区正例的 Recall@10 分别为 60.00% 和 18.00%。5,000 题的构建、查询与评估也通过，同次计时剪枝耗时 1.41 秒，历史稠密实现在该小样本耗时 1.05 秒。

## 复跑

在 `SOF-analy` 目录运行。`--questions` 指向完整问题 Parquet，若数据存放在其他位置，替换路径即可。

```sh
python -m pip install -r requirements-bm25.txt
python -m evaluation.experiments.retrieval.sample_manifest --questions ../so_questions_mysql.parquet --labels evaluation/pilot_labels.csv --output outputs/bm25-data/sample-50000.txt
python run_local.py bm25-build --questions ../so_questions_mysql.parquet --sample-ids outputs/bm25-data/sample-50000.txt --labels evaluation/pilot_labels.csv --output outputs/bm25-50000-generic
python run_local.py query --id 1655599 --output outputs/bm25-50000-generic
python run_local.py evaluate --labels evaluation/pilot_labels.csv --output outputs/bm25-50000-generic
python -m evaluation.experiments.retrieval.benchmark --questions ../so_questions_mysql.parquet --sample-ids outputs/bm25-data/sample-50000.txt --labels evaluation/pilot_labels.csv --output outputs/bm25-50000-generic
```

最后一条命令可加 `--postlinks <本地文件>`，使用原实验引用的公开 [PostLinks Parquet](https://datasets-documentation.s3.eu-west-3.amazonaws.com/stackoverflow/parquet/postlinks.parquet)。每次构建的 Parquet 表在输出目录的 `run-*` 目录内，`build.json` 记录所用目录、各阶段耗时和指标。对照命令会生成 `comparison.json`。

复跑完全链接时，使用开发集阈值，或通过 `--cluster-threshold` 指定阈值。`--cluster-budget` 可限制额外题对评分。

```sh
python run_local.py bm25-build --questions ../so_questions_mysql.parquet --sample-ids outputs/bm25-data/sample-50000.txt --labels evaluation/pilot_labels.csv --complete-link --output outputs/bm25-50000-complete-link
python run_local.py query --id 1655599 --output outputs/bm25-50000-complete-link
python -m evaluation.experiments.retrieval.benchmark --questions ../so_questions_mysql.parquet --sample-ids outputs/bm25-data/sample-50000.txt --labels evaluation/pilot_labels.csv --output outputs/bm25-50000-complete-link --postlinks outputs/bm25-data/postlinks.parquet
```
