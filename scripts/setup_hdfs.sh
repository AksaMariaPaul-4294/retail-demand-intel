#!/usr/bin/env bash
# One-time HDFS setup for the project (run after start-dfs.sh / start-yarn.sh).
# Creates the layer folders and uploads the RAW files unchanged.
set -euo pipefail
cd "$(dirname "$0")/.."
BASE=$(python3 -c "import sys; sys.path.insert(0,'src'); from retail.config import load_config; print(load_config()['storage']['hdfs_base'])")
if [[ "$BASE" == *CHANGE_ME* ]]; then echo "Edit storage.hdfs_base in config/config.yaml first (e.g. /user/$USER/retail)"; exit 1; fi

echo "== Hadoop daemons =="; jps
for d in raw bronze quarantine silver gold stream/landing stream/output stream/checkpoints mapreduce pig; do
  hdfs dfs -mkdir -p "$BASE/$d"
done
# Raw zone is write-once: -f only overwrites with the same source file
hdfs dfs -put -f data/raw/online_retail_II.csv "$BASE/raw/"
[[ -f data/raw/online_retail_II.xlsx ]] && hdfs dfs -put -f data/raw/online_retail_II.xlsx "$BASE/raw/"
echo "== HDFS layout =="; hdfs dfs -ls -R "$BASE" | head -30
echo "== Raw zone size =="; hdfs dfs -du -h "$BASE/raw"
echo "== Block report for the raw file =="; hdfs fsck "$BASE/raw/online_retail_II.csv" -files -blocks | tail -12
