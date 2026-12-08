# Runbook

## 0. One-time setup (WSL2 Ubuntu, single-node Hadoop)
```bash
# Limit WSL memory (Windows side): create C:\Users\<you>\.wslconfig with
#   [wsl2]
#   memory=8GB
#   processors=4
# then in PowerShell:  wsl --shutdown   and reopen Ubuntu.

cd ~/retail-demand-intel
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
java -version            # Java 17 or 21 required by Spark 4
```
Put the dataset in `data/raw/` (`online_retail_II.xlsx`) and convert it once:
```bash
python scripts/convert_xlsx.py data/raw/online_retail_II.xlsx data/raw/online_retail_II.csv
```

## 1. Run on HDFS (cluster mode)
```bash
start-dfs.sh && start-yarn.sh && jps          # NameNode, DataNode, ResourceManager, NodeManager
# config/config.yaml:  storage.mode: hdfs   storage.hdfs_base: /user/<you>/retail
bash scripts/setup_hdfs.sh                    # creates layers, uploads raw file, shows blocks (fsck)
bash scripts/run_all.sh                       # pipeline -> MapReduce -> models -> inventory -> tests
pig -x mapreduce -Dmapreduce.job.queuename=default \
    -param SILVER=/user/<you>/retail/silver/sales_csv -param OUT=/user/<you>/retail/pig pig/store_month_kpis.pig
mkdir -p artifacts/pig && hdfs dfs -get -f /user/<you>/retail/pig/store_month artifacts/pig/
PYTHONPATH=src python -m retail.crosscheck pig
streamlit run app/streamlit_app.py            # http://localhost:8501
```
To submit Spark to YARN instead of local mode set `spark.master: yarn` (queue `default` is applied automatically).

## 2. Run without Hadoop (local mode)
`storage.mode: local` → everything runs under `./data`. `bash scripts/run_all.sh` uses Unix pipes for the MapReduce step.

## 3. Simulated streaming demo (two terminals)
```bash
# terminal 1 – consumer (Spark Structured Streaming)
PYTHONPATH=src python -m retail.streaming --seconds 120
# terminal 2 – producer (replays one day-file every 5 s with hdfs dfs -put -)
bash scripts/stream_replay.sh 5
```
Re-running: delete `stream/landing`, `stream/output` and `stream/checkpoints` (HDFS or ./data) and `artifacts/stream_metrics.jsonl`; the checkpoint otherwise remembers processed files (exactly-once).

## 4. Individual stages
| Command | What it does | Typical time* |
|---|---|---|
| `python -m retail.pipeline --stage bronze` | raw CSV → bronze Parquet (+ contract checks) | 15 s |
| `... --stage silver` | validate, dedup, quarantine, returns, conform | 60 s |
| `... --stage gold` | daily grid, profiles, features (+ 14 future days) | 80 s |
| `... --stage kpis` | 9 Spark SQL KPI views, serving exports, storage benchmark | 45 s |
| `python -m retail.forecasting.backtest` | 4-fold backtest, error analysis, SHAP, cold start | 4 min |
| `python -m retail.forecasting.mllib_model` | Spark MLlib GBT + RF on the same folds | 6 min |
| `python -m retail.forecasting.operational` | final model, 14-day forecast for all active series | 3 min |
| `python -m retail.inventory.replenish` | risk, safety stock, ROP, orders | 10 s |
| `python -m retail.inventory.simulate` | 300 series × 4 policies × 4 scenarios | 10 s |
| `pytest -q` | 69 tests | 1 min |
\*2-core cloud VM; a 4-core laptop is similar or faster. All commands need `PYTHONPATH=src` (set by run_all.sh) or `cd src`.

## 5. Monitoring — where to look
* `artifacts/runs/latest_run.json` and `run_*.json` – status, row counts, DQ results, timings per step
* `artifacts/logs/pipeline.log` – full log
* Dashboard → *Model & data health* – DQ checks, cross-checks, stream batches, fold metrics

## 6. Failure modes & recovery
| Symptom | Likely cause | Action |
|---|---|---|
| `DataQualityError: ... silver_no_exact_duplicates` | dedup key changed or new duplicate pattern | Inspect `quarantine/duplicates`; the run stops *before* gold, so downstream data stays at the last good version. |
| `row_reconciliation ... FAILED` | rows lost between layers | Compare counts in the manifest; never publish until it passes. |
| `raw_has_expected_columns FAILED` | source schema changed | Update `schemas.RAW_SCHEMA` deliberately; contract prevents silent type changes. |
| `java.lang.OutOfMemoryError` | laptop RAM | Close browsers; lower `spark.driver_memory` / `shuffle_partitions`; check `.wslconfig`. |
| `Connection refused :9000` | HDFS not running / safe mode | `start-dfs.sh`; `hdfs dfsadmin -safemode leave`. |
| YARN job stuck ACCEPTED | wrong queue | `-D mapreduce.job.queuename=default` / `spark.yarn.queue`. |
| Stream re-processes nothing | checkpoint already saw the files | delete checkpoint folder (see §3). |
| Dashboard "Missing artifact" | stages not run | `bash scripts/run_all.sh`. |
| Stage fails halfway | any exception | manifest marks the step FAILED with the error; fix and re-run **only that stage** – stages overwrite their own output (idempotent). |
