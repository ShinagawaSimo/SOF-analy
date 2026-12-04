# 集群复现

在已有 Spark Standalone 和 HDFS 的环境运行以下步骤。Driver 需安装对应版本的 `graphframes-py`，Driver 和 Worker 使用相同的 Python 主次版本。集群试跑使用 Spark 3.5.8、Python 3.11、JDK 17、GraphFrames 0.12.3。HDFS 客户端可按集群实际设置选择 `JAVA_HOME` 和 `HADOOP_CONF_DIR`。地址、认证配置和 Python 路径通过环境传入。

## 固定样本与提交

从项目根目录执行。设置 `INPUT_HDFS` 为问题表的 HDFS URI，`RUN_HDFS` 为新的 HDFS 运行目录，`SPARK_MASTER` 为 Standalone Master URL，`SPARK_SUBMIT` 为对应的可执行文件。配有私有 Spark 配置时设置 `SPARK_PROPERTIES_FILE`。默认从 `.ivy/jars/` 读取两个 GraphFrames JAR，也可以设置 `GRAPHFRAMES_JAR_DIR`。

```sh
export SPARK_MASTER='spark://driver.example:7077'
export INPUT_HDFS='hdfs://namenode.example:8020/project/input/so_questions_mysql.parquet'
export RUN_HDFS='hdfs://namenode.example:8020/project/runs/pilot-5000'
mkdir -p outputs/cluster-input
hdfs dfs -mkdir -p "$RUN_HDFS/events"
hdfs dfs -get "$INPUT_HDFS" outputs/cluster-input/questions.parquet
.venv/bin/python -m cluster.make_sample outputs/cluster-input/questions.parquet \
  evaluation/sample-ids.txt outputs/cluster-input/fixed-sample.parquet
hdfs dfs -put outputs/cluster-input/fixed-sample.parquet "$RUN_HDFS/fixed-sample.parquet"
bash cluster/submit.sh "$RUN_HDFS/fixed-sample.parquet" "$RUN_HDFS" outputs/cluster-driver
```

若直接读取整张问题表，将 `submit.sh` 的首个参数换成 `"$INPUT_HDFS"`。固定 ID 清单仍会约束最终样本。`cluster/spark_shared_smoke.py` 可用同一套 `spark-submit --master ...` 参数验证 HDFS 往返读写，脚本接收 `--input` 和 `--output` 目录。

## 下载结果与复核

复制 Driver 的 `build.json` 到推理节点。从项目根目录运行 `cluster/review.sh`，传入该元数据、新建的导出目录、模型目录与输出目录。`PYTHON` 和 `HDFS` 可指定推理端的 Python 和 HDFS 客户端。模型权重的版本见项目 README。x86 试跑使用同一修订版的 `onnx/model_quint8_avx2.onnx`，部署时保存为模型目录中的 `model.onnx`。

```sh
mkdir -p outputs/cluster-migration/lexical
cp outputs/cluster-driver/build.json outputs/cluster-migration/lexical/
PYTHON=.venv/bin/python bash cluster/review.sh outputs/cluster-driver/build.json \
  outputs/review-input models/quora-distilroberta-base outputs/cluster-migration/model
for table in questions candidates directed_candidates baseline retrieval clusters; do
  hdfs dfs -get "$RUN_HDFS/lexical/$table" outputs/cluster-migration/lexical/
done
set -o pipefail
APP_ID=$(.venv/bin/python -c 'import json; print(json.load(open("outputs/cluster-driver/build.json"))["application_id"])')
hdfs dfs -cat "$RUN_HDFS/events/$APP_ID" | \
  .venv/bin/python -m cluster.event_summary > outputs/cluster-migration/spark-events.json
```

将复核结果上传至本次运行目录并记录 HDFS 回读校验值。

```sh
hdfs dfs -mkdir -p "$RUN_HDFS/guarded-clusters"
hdfs dfs -put outputs/cluster-migration/model/guarded-clusters/part-00000.parquet "$RUN_HDFS/guarded-clusters/"
hdfs dfs -cat "$RUN_HDFS/guarded-clusters/part-00000.parquet" | \
  shasum -a 256 | cut -d ' ' -f 1 > outputs/cluster-migration/model/hdfs-guarded.sha256
```

用同一清单和词法阈值构建本地参考，再生成报告。将 `model-worker` 换成推理实际执行位置。

```sh
.venv/bin/python run_local.py build --scorer title-heavy --threshold 0.39 \
  --sample-ids evaluation/sample-ids.txt --labels evaluation/pilot_labels.csv \
  --output outputs/scoring-experiment/local
.venv/bin/python -m evaluation.experiments.clustering.compare_runs model-worker
.venv/bin/python -m evaluation.experiments.clustering.report
```
