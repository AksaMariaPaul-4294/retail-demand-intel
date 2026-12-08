#!/usr/bin/env bash
# Runs the raw-data profiling job with Hadoop Streaming on YARN, then copies the
# result to artifacts/mapreduce_profile.tsv for the Spark cross-check.
#
#   bash mapreduce/run_mapreduce.sh            # on the cluster (HDFS + YARN)
#   bash mapreduce/run_mapreduce.sh --local    # same logic with Unix pipes (no Hadoop)
set -euo pipefail
cd "$(dirname "$0")/.."

HDFS_BASE=$(python3 -c "import sys; sys.path.insert(0,'src'); from retail.config import load_config; print(load_config()['storage']['hdfs_base'])")
QUEUE=$(python3 -c "import sys; sys.path.insert(0,'src'); from retail.config import load_config; print(load_config()['spark']['yarn_queue'])")
RAW_FILE=online_retail_II.csv
OUT_LOCAL=artifacts/mapreduce_profile.tsv
mkdir -p artifacts

if [[ "${1:-}" == "--local" ]]; then
  echo "[local] cat | mapper | sort | reducer   (simulates map -> shuffle/sort -> reduce)"
  tail -n +2 "data/raw/$RAW_FILE" | python3 mapreduce/mapper.py | sort -t$'\t' -k1,1 | python3 mapreduce/reducer.py > "$OUT_LOCAL"
else
  STREAMING_JAR=$(ls "$HADOOP_HOME"/share/hadoop/tools/lib/hadoop-streaming-*.jar | head -1)
  IN="$HDFS_BASE/raw/$RAW_FILE"
  OUT="$HDFS_BASE/mapreduce/raw_profile"
  hdfs dfs -rm -r -f "$OUT"
  hadoop jar "$STREAMING_JAR" \
    -D mapreduce.job.queuename="$QUEUE" \
    -D mapreduce.job.name="retail-raw-profile" \
    -D mapreduce.job.reduces=2 \
    -files mapreduce/mapper.py,mapreduce/reducer.py \
    -mapper "python3 mapper.py" \
    -reducer "python3 reducer.py" \
    -input "$IN" \
    -output "$OUT"
  hdfs dfs -cat "$OUT"/part-* | sort > "$OUT_LOCAL"
fi
echo "MapReduce profile written to $OUT_LOCAL"
head -20 "$OUT_LOCAL"
