#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 3 ]]; then
    echo "Usage: $0 QUESTIONS_HDFS RUN_HDFS DRIVER_OUTPUT" >&2
    exit 2
fi
: "${SPARK_MASTER:?Set SPARK_MASTER to your Spark Standalone URL}"
root=$(cd -- "$(dirname -- "$0")/.." && pwd)
cd "$root"

run_hdfs=${2%/}
driver_output=$3
mkdir -p "$driver_output"
source_zip="$driver_output/so-dedup-src.zip"
zip -q -FS -r "$source_zip" so_dedup -i '*.py'

jar_dir=${GRAPHFRAMES_JAR_DIR:-$root/.ivy/jars}
graphframes="$jar_dir/graphframes-spark3_2.12-0.12.3.jar"
graphx="$jar_dir/graphframes-graphx-spark3_2.12-0.12.3.jar"
if [[ ! -r "$graphframes" || ! -r "$graphx" ]]; then
    echo "Put both GraphFrames 0.12.3 JARs in $jar_dir or set GRAPHFRAMES_JAR_DIR." >&2
    exit 2
fi

if [[ -n ${SPARK_PROPERTIES_FILE:-} ]]; then
    set -- "$@" --properties-file "$SPARK_PROPERTIES_FILE"
fi
questions_hdfs=$1
shift 3

exec "${SPARK_SUBMIT:-spark-submit}" "$@" \
    --master "$SPARK_MASTER" --deploy-mode client \
    --driver-memory 1g --executor-memory 768m --executor-cores 1 --total-executor-cores 3 \
    --conf spark.eventLog.enabled=true --conf "spark.eventLog.dir=$run_hdfs/events" \
    --conf spark.eventLog.compress=false --conf spark.sql.adaptive.coalescePartitions.enabled=false \
    --jars "$graphframes,$graphx" --py-files "$source_zip" run_local.py build \
    --master "$SPARK_MASTER" --questions "$questions_hdfs" \
    --sample-size 5000 --sample-ids evaluation/sample-ids.txt --labels evaluation/pilot_labels.csv \
    --scorer title-heavy --threshold 0.39 --shuffle-partitions 16 \
    --shared-output "$run_hdfs/lexical" --output "$driver_output"
