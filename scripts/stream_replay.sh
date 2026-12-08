#!/usr/bin/env bash
# SIMULATED STREAMING: replays one day-file every N seconds into the landing zone.
# In HDFS mode it streams each file through standard input with `hdfs dfs -put -`
# so no intermediate copy is created in HDFS.
#
#   bash scripts/stream_replay.sh 5          # one file every 5 seconds
# Start the consumer in another terminal first:  python -m retail.streaming --seconds 180
set -euo pipefail
cd "$(dirname "$0")/.."
INTERVAL=${1:-5}
MODE=$(python3 -c "import sys; sys.path.insert(0,'src'); from retail.config import load_config; print(load_config().storage_mode)")
LANDING=$(python3 -c "import sys; sys.path.insert(0,'src'); from retail.config import load_config; print(load_config().layer_path('stream_landing'))")
LANDING=${LANDING#file://}   # local mode: plain folder path

[[ -d data/stream/source ]] || python3 scripts/make_stream_files.py --days 14

if [[ "$MODE" == "hdfs" ]]; then
  hdfs dfs -mkdir -p "$LANDING"
else
  mkdir -p "$LANDING"
fi

for f in data/stream/source/day_*.csv; do
  name=$(basename "$f")
  if [[ "$MODE" == "hdfs" ]]; then
    # write to a temp name then rename -> Spark never sees a half-written file
    cat "$f" | hdfs dfs -put -f - "$LANDING/.${name}.tmp"
    hdfs dfs -mv "$LANDING/.${name}.tmp" "$LANDING/$name"
  else
    cp "$f" "$LANDING/.${name}.tmp" && mv "$LANDING/.${name}.tmp" "$LANDING/$name"
  fi
  echo "$(date +%H:%M:%S)  landed $name ($(($(wc -l < "$f") - 1)) rows)"
  sleep "$INTERVAL"
done
echo "Replay finished."
