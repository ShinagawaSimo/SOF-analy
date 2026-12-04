"""Render a Markdown report for the cluster pilot comparison."""

import argparse
import json
from pathlib import Path

import pyarrow.parquet as pq

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--output", type=Path, default=Path("outputs/cluster-migration"))
output = parser.parse_args().output
comparison = json.loads((output / "comparison.json").read_text())
executions = comparison["execution"]
spark = executions["cluster"]
model = executions["model"]
migration = comparison["migration"]
event = executions["spark_events"]
local_data = comparison["local_reference"]
cluster_data = comparison["cluster_lexical"]
model_data = comparison["cluster_with_model"]


def percent(value):
    return f"{100 * value:.2f}%"


def row(name, data):
    marks = " / ".join(str(data[key]) for key in ("tp", "fp", "fn"))
    return f"| {name} | {percent(data['precision'])} | {percent(data['recall'])} | {percent(data['f1'])} | {marks} |"


def seconds(value):
    return f"{value:.2f} 秒"


def changes(data):
    return data["missing_from_cluster"] + data["new_on_cluster"] + data["changed_common"]


hosts = "、".join(f"`{ip}` {n} 个" for ip, n in sorted(event["successful_tasks_per_host"].items()))
candidate = migration["candidate_pairs"]
if candidate["same_keys"]:
    score_diff = candidate["max_score_delta"]
    candidate_comparison = f"候选集合一致，总分最大绝对差 `{score_diff:.3g}`。" if score_diff is not None else "候选集合一致。"
else:
    candidate_comparison = f"仅本地出现 {candidate['only_local']:,} 对，仅集群出现 {candidate['only_cluster']:,} 对。"

before = cluster_data["clusters"]
after = model_data["clusters"]
gain = 100 * (after["recall"] - before["recall"])
sample = comparison["evaluation_sample"]
local_model = comparison["local_reference_with_guarded_model"]

case_lines = []
case_changes = model["cluster_results"]["test"]["changed_pairs"]
if case_changes:
    questions = pq.read_table(output / "lexical/questions", columns=["question_id", "title"]).to_pylist()
    titles = {q["question_id"]: q["title"] for q in questions}
    for case in case_changes[:3]:
        left, right = case["pair"]
        outcome = "找回" if case["duplicate"] else "误合并"
        case_lines.append(f"- {outcome} `{left}` 与 `{right}`。标注意图为「{case['note']}」。题目为 _{titles[left]}_ 和 _{titles[right]}_。")
    case_summary = "\n".join(case_lines)
else:
    cases = json.loads((output / "lexical/evaluation.json").read_text())["missed_duplicates"]
    sample_case = cases[0]
    left, right = sample_case["pair"]
    stage = {"candidate generation": "候选筛选", "pair score": "词法评分", "representative verification": "代表题复核"}[sample_case["stage"]]
    case_summary = f"复核未改变任何留出对的成簇结果。例 `{left}` 与 `{right}`（{sample_case['note']}）在{stage}后仍为漏判。"

export_time = executions["model_input_export_seconds"]
stage_time = executions["measured_pipeline_stage_seconds"]

doc = f"""# 集群迁移与小模型复核

正式应用 `{spark['application_id']}` 的集群栏取自本轮 Parquet 和执行日志。使用相同的 5,000 个问题 ID、`title-heavy`（标题 70%、正文 25%、标签 5%）和词法阈值 `0.39`。留出集有 {sample['test_pairs']} 个已标注题对，其中 {sample['test_positives']} 对为重复题。

## 检索

| 方法 | 无向候选数 | 候选召回率 | 仅标题 Recall@10 | 三字段 Recall@10 |
|---|---:|---:|---:|---:|
| 本地词法参考 | {executions['local_reference']['candidate_pairs']:,} | {percent(local_data['candidate_recall'])} | {percent(local_data['title_baseline_recall_at_10']['mean_recall'])} | {percent(local_data['recall_at_10']['mean_recall'])} |
| 集群词法 | {spark['candidate_pairs']:,} | {percent(cluster_data['candidate_recall'])} | {percent(cluster_data['title_baseline_recall_at_10']['mean_recall'])} | {percent(cluster_data['recall_at_10']['mean_recall'])} |
| 集群词法加模型复核 | {spark['candidate_pairs']:,} | {percent(model_data['candidate_recall'])} | {percent(model_data['title_baseline_recall_at_10']['mean_recall'])} | {percent(model_data['recall_at_10']['mean_recall'])} |

候选召回率按已知重复题对计算。Recall@10 按 {cluster_data['recall_at_10']['queries']} 个有已知重复目标的查询取平均。小模型只参与临界题对的成簇决策，复用集群词法检索列表。

## 判重与最终成簇

| 方法和评估层级 | 精确率 | 召回率 | F1 | 正确判重 / 误判 / 漏判 |
|---|---:|---:|---:|---:|
{row('本地词法 · 直接题对', local_data['pair_classifier'])}
{row('集群词法 · 直接题对', cluster_data['pair_classifier'])}
{row('集群加模型 · 直接题对', model_data['pair_classifier'])}
{row('本地词法 · 最终簇', local_data['clusters'])}
{row('集群词法 · 最终簇', before)}
{row('集群加模型 · 最终簇', after)}

直接题对层统计达到词法阈值或被模型放行的候选。最终簇层按两题是否归入同一簇计数。相比集群词法，最终簇召回变化 {gain:+.2f} 个百分点。历史本地模型复核的最终簇召回率为 {percent(local_model['recall'])}。

{case_summary}

留出集来自少量定向标注意图组，且参与过前序对照。以上数字描述该试跑样本。

## 迁移一致性

- 5,000 个样本 ID 和七列原始算法输入完整匹配。{candidate_comparison} [输入核对](sample-source-verification.json) · [词法逐表核对](lexical-alignment.json)
- Top-10 比对 {migration['top10_rank']['cluster_rows']:,} 个名次位置，有 {changes(migration['top10_rank']):,} 个缺失、新增或变化。
- 词法阶段核对全部 {migration['cluster_assignments']['cluster_rows']:,} 条簇归属，有 {changes(migration['cluster_assignments']):,} 条缺失、新增或变化。复核后仍然一题一条记录，原有多题簇的 {migration['model_cluster_validation']['protected_existing_multi_member_assignments']:,} 条成员归属完全一致。
- 词法结果共 {spark['clusters']['total']:,} 个簇，含 {spark['clusters']['multi_member']:,} 个多题簇。复核后共 {migration['model_cluster_validation']['clusters_total']:,} 个簇，含 {migration['model_cluster_validation']['multi_member_clusters']:,} 个多题簇，改变 {model['singleton_membership_changes']:,} 条原单题簇归属。

## 节点与耗时

- 本地参考使用 Spark 3.5.7，词法构建 {seconds(executions['local_reference']['seconds'])}。集群使用 Spark {event['spark_version']} 和 GraphFrames 0.12.3。Spark 成功任务由 {hosts} 分担。提交配置为 Driver 1 GiB、Executor 768 MiB，每个 1 核，总计 3 核。
- 初次 HDFS 扫描过慢，改用从同一 HDFS 原表按清单提取的 5,000 题切片。另一次因 Driver 未加载 GraphFrames 失败。用 `spark-submit --jars` 显式提交两个 JAR，通过小图验证后重跑。正式作业使用 16 个 shuffle 分区，并关闭 AQE 的分区合并。
- 模型在 `{executions['model_location']}` 的 CentOS 7 x86-64 CPU 上运行，ONNX Runtime 1.16.3。使用同一模型修订版 `f62e7a4b20b97195c2868e53ec59126df5eac743` 的 x86 量化权重，有效词法分区间 `[0.30, 0.39)`，模型门槛 `0.02`。区间内 {model['band_pairs']:,} 对，符合独立题规则并实际推理 {model['evaluated_model_pairs']:,} 对，达到门槛 {model['promoted_candidate_edges']:,} 对。
- Spark 应用时长 {seconds(event['application_seconds'])}，其中词法构建 {seconds(spark['seconds'])}。推理节点下载 HDFS 输入 {seconds(export_time)}，模型加载与推理 {seconds(model['model_seconds'])}，复核阶段共 {seconds(model['seconds'])}。构建、模型输入下载和复核三段实测累计 {seconds(stage_time)}，计时涵盖 Parquet 生成。作业启动、试跑排队、一次性准备和最终 HDFS 回传另计。

## 结果位置

- 词法 Parquet 和检查点 `{spark['table_root']}`
- 模型复核簇 `{executions['guarded_hdfs_path']}`。HDFS 回读的 SHA-256 为 `{executions['guarded_hdfs_sha256']}`。
- [三组指标和验收 JSON](comparison.json) · [Spark 事件摘要](spark-events.json)
"""
(output / "findings.md").write_text(doc, encoding="utf-8")
