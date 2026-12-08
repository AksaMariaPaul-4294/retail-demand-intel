#!/usr/bin/env bash
# Full reproducible run:  pipeline -> MapReduce cross-check -> forecasting -> inventory -> tests
#   bash scripts/run_all.sh           (uses storage.mode from config/config.yaml)
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src:${PYTHONPATH:-}"
MODE=$(python3 -c "from retail.config import load_config; print(load_config().storage_mode)")
echo "Storage mode: $MODE"

python3 -m retail.pipeline --stage all
if [[ "$MODE" == "hdfs" ]]; then bash mapreduce/run_mapreduce.sh; else bash mapreduce/run_mapreduce.sh --local; fi
python3 -m retail.crosscheck mapreduce
python3 -m retail.forecasting.backtest
python3 -m retail.forecasting.mllib_model
python3 -m retail.forecasting.operational
python3 -m retail.inventory.replenish
python3 -m retail.inventory.simulate
python3 -m pytest -q tests
echo "Done. Start the dashboard with:  streamlit run app/streamlit_app.py"
