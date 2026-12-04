# 50,000 题检索、判重和聚类实验

四种召回方法使用同一批 50,000 题，每题最多保留 100 个候选。对照包含原来的 100 个留出标注题对，其中正例 45 对。另用 27 对和原标注分组隔离的社区重复题验证召回。原 MinHash 栏来自 Spark 输出回读，其余方案在本地对同一份 Parquet 切片运行。样本清单 SHA-256 为 `544071e96b2b27b3aed189573f6aefdf686f6bb3e783cc825be3b25373fcfab9`。

## 召回实验

| 方法 | 留出集候选召回 | 留出集 Recall@10 | 额外社区正例候选召回 | 社区正例 Recall@10 |
|---|---:|---:|---:|---:|
| MinHash 词法流程 | 23/45，51.11% | 29.84% | 7/27，25.93% | 14.00% |
| 标题加权 BM25 | 41/45，91.11% | 30.16% | 14/27，51.85% | 16.40% |
| MiniLM 向量 | 28/45，62.22% | 21.43% | 14/27，51.85% | 16.00% |
| BM25 加向量，RRF 融合 | 37/45，82.22% | 32.70% | 16/27，59.26% | 20.40% |

BM25 找回原 MinHash 漏掉的 22 对中的 18 对。融合对原 45 对的候选覆盖低于 BM25，在额外 27 对上覆盖最高。本地 BM25 构建加检索约 41.6 秒，MiniLM 编码约 155.2 秒，向量检索和融合耗时见指标 JSON。语义实验用 CPU 精确计算向量相似度。文本沿用可见正文清洗，并删除旧版重复提示。

## 监督题对判重

训练使用公开的 Stack Overflow `PostLinks` 第 0、3、6 个 Parquet 行组。取 2,291 对社区标记的重复题，并从不同已知重复组间抽取同量普通链接作弱负例。按这些行组中可见的重复关系排除与 50,000 题重叠的训练组。逻辑回归使用标题、正文、标签和向量特征。词法对照使用相同候选和重新计算的词法特征，两组阈值均在原开发集按至少 85% 精确率选定。 [公开数据说明](https://clickhouse.com/docs/getting-started/example-datasets/stackoverflow) · [链接字段定义](https://meta.stackexchange.com/questions/2677/database-schema-documentation-for-the-public-data-dump-and-sede/2678#PostLinks)

| 候选 | 打分 | 留出集精确率 | 留出集召回率 | F1 | 正确 / 误判 / 漏判 |
|---|---|---:|---:|---:|---:|
| BM25 | 加权词法 | 80.00% | 88.89% | 84.21% | 40 / 10 / 5 |
| BM25 | 监督逻辑回归 | 83.78% | 68.89% | 75.61% | 31 / 6 / 14 |
| 混合 | 加权词法 | 82.22% | 82.22% | 82.22% | 37 / 8 / 8 |
| 混合 | 监督逻辑回归 | 82.35% | 62.22% | 70.89% | 28 / 6 / 17 |

监督模型减少了误判，但两组的题对 F1 都低于同候选词法对照。普通链接标签有噪声，可用人工核查难负例作下一轮对照。

## 正负证据聚类

使用上表监督模型的同一批打分。连通分量只使用超过门槛的边。带符号的相关聚类近似实现从单题开始，每次贪心合并能增大保留证据总权重的两簇。超过门槛的边提供正证据，低于门槛的已评分边提供负证据。候选表之外的题对权重为零。

| 候选 | 聚类 | 最大簇 | 最终精确率 | 最终召回率 | 最终 F1 | 正确 / 误合并 / 漏判 |
|---|---|---:|---:|---:|---:|---:|
| BM25 | 连通分量 | 49,140 | 45.00% | 100.00% | 62.07% | 45 / 55 / 0 |
| BM25 | 正负证据合簇 | 10,805 | 95.83% | 51.11% | 66.67% | 23 / 1 / 22 |
| 混合 | 连通分量 | 49,700 | 45.00% | 100.00% | 62.07% | 45 / 55 / 0 |
| 混合 | 正负证据合簇 | 23,909 | 42.22% | 42.22% | 42.22% | 19 / 26 / 26 |

正负证据在 BM25 路线上改善了留出集聚类 F1，最大簇仍达到 10,805 题。可确认的改进主要在候选召回。新簇输出和全部 50,000 个 ID 已核对。额外社区标注只有正例，适用于验证召回。

## 复现

从项目根目录执行，准备上次 Spark 试跑的 `outputs/cluster-scale-50000/sample-ids.txt` 和 `evaluation.json`，以及 README 中的 MiniLM ONNX 文件。监督阶段的 `training-links.parquet` 由公开 PostLinks 文件的第 0、3、6 个行组提取 `PostId`、`RelatedPostId`、`LinkTypeId` 三列得到。

```sh
mkdir -p outputs/fundamental-50000
.venv/bin/python -m cluster.make_sample so_questions_mysql.parquet \
  outputs/cluster-scale-50000/sample-ids.txt outputs/fundamental-50000/sample.parquet
.venv/bin/python -m pip install --target outputs/fundamental-50000/deps \
  scipy==1.15.3 scikit-learn==1.6.1 joblib==1.4.2 threadpoolctl==3.6.0
export PYTHONPATH="$PWD/outputs/fundamental-50000/deps"
.venv/bin/python -m evaluation.experiments.retrieval.scale encode
.venv/bin/python -m evaluation.experiments.retrieval.scale bm25
.venv/bin/python -m evaluation.experiments.retrieval.scale compare
curl -fL https://datasets-documentation.s3.eu-west-3.amazonaws.com/stackoverflow/parquet/postlinks.parquet \
  -o outputs/fundamental-50000/postlinks.parquet
.venv/bin/python - <<'PY'
import pyarrow.parquet as pq

path = "outputs/fundamental-50000"
source = pq.ParquetFile(f"{path}/postlinks.parquet")
links = source.read_row_groups([0, 3, 6], columns=["PostId", "RelatedPostId", "LinkTypeId"])
pq.write_table(links, f"{path}/training-links.parquet")
PY
.venv/bin/python -m evaluation.experiments.clustering.scale --ranking bm25 \
  --postlinks outputs/fundamental-50000/training-links.parquet
.venv/bin/python -m evaluation.experiments.clustering.scale --ranking hybrid \
  --postlinks outputs/fundamental-50000/training-links.parquet
```

[完整实测指标](metrics.json)
