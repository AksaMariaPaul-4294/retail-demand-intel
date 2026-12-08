# Retail Demand Forecasting & Inventory Replenishment Intelligence


An end-to-end decision-support product for a **store / inventory manager**: it forecasts daily demand for every
store × SKU, estimates the probability of running out over 7/14 days, and recommends **what to order, how much and by when**,
on a Hadoop + Spark data platform.

![Architecture](docs/architecture.png)

## Highlights
| Area | What was built | Evidence |
|---|---|---|
| Data engineering | HDFS raw → bronze → silver (+quarantine, returns) → gold layers; schema contracts; 15 DQ checks; row reconciliation; run manifests | 1,067,371 = 1,003,212 clean + 29,822 rejected + 34,337 duplicates ✓ |
| Big data processing | PySpark DataFrames, window functions, broadcast joins, 9 Spark SQL KPI views, partitioned Parquet, 6.7 M-row daily grid | Partitioned Parquet query ~4–5× faster than a CSV scan (timings vary per run); partition pruning visible in the physical plan |
| Hadoop ecosystem | Hadoop Streaming **MapReduce** profiler, **Pig** KPI cross-check, **Hive** external tables, **HDFS** stream replay (`hdfs dfs -put -`) | MapReduce and Spark agree on every counter |
| Streaming | Spark **Structured Streaming** micro-batches over replayed daily files (labelled *simulated*) | per-batch metrics in `artifacts/stream_metrics.jsonl` |
| Forecasting | LightGBM global model (Tweedie + P50/P90 quantiles) vs naive / seasonal-naive / MA28 and **Spark MLlib** GBT/RF; 4-fold rolling-origin backtest, leakage-safe lags ≥ 14 days | 14-day-total WAPE **51.6%** vs 57.1% best baseline; P90 coverage **91.5%** |
| Inventory | Safety stock with demand + lead-time uncertainty, reorder point, order qty/date, stockout risk, lost sales, excess stock; cold-start rule | 7,429 active series scored |
| Stretch goals | Policy simulator: 4 policies × promotion/supplier-delay shocks | Forecast-driven ordering: fill rate 95.4% vs 91.0% static, lost sales −54% |
| Product | 7-page Streamlit dashboard with filters, what-if sliders, CSV export, OBSERVED/PREDICTED/SIMULATED badges | headless test renders every page |
| Quality | 69 automated tests (unit, data-quality, integration pipeline→UI, acceptance), GitHub Actions CI | `pytest -q` |

## Quick start
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt                    # Java 17/21 must be installed
# download online_retail_II.xlsx from UCI into data/raw/, then:
python scripts/convert_xlsx.py data/raw/online_retail_II.xlsx data/raw/online_retail_II.csv
bash scripts/run_all.sh                            # ~15 min end-to-end
streamlit run app/streamlit_app.py                 # http://localhost:8501
```
**HDFS / YARN mode**: set `storage.mode: hdfs` and `storage.hdfs_base: /user/<you>/retail` in
`config/config.yaml`, start Hadoop, then `bash scripts/setup_hdfs.sh && bash scripts/run_all.sh`. Full steps,
Pig, streaming and troubleshooting: **[docs/runbook.md](docs/runbook.md)**.

## Repository layout
```
config/config.yaml          single configuration (storage mode, HDFS path, Spark resources, business rules)
src/retail/
  pipeline.py               Spark pipeline stages bronze | silver | gold | kpis   (python -m retail.pipeline)
  transforms.py             pure DataFrame transformations (unit-tested)
  quality.py, schemas.py    data contracts and data-quality checks
  sql/*.sql                 9 Spark SQL KPI views
  streaming.py              Structured Streaming consumer (simulated stream)
  crosscheck.py             MapReduce vs Spark, Pig vs Spark SQL
  forecasting/              baselines, LightGBM, MLlib, backtest, cold start, operational forecast
  inventory/                safety stock & risk maths, recommendations, policy simulator
mapreduce/                  Hadoop Streaming mapper/reducer + runner
pig/                        Pig Latin cross-check script
hive/                       HiveQL external tables over the HDFS Parquet layers
scripts/                    convert_xlsx, setup_hdfs, stream replay, run_all
app/streamlit_app.py        manager dashboard
tests/                      69 tests (pytest)
docs/                       requirements, dataset card, model card, runbook, operations, limitations
```

## Documentation
* [Business case, requirements, KPIs, user stories & acceptance criteria](docs/requirements.md)
* [Dataset card](docs/dataset_card.md) · [Model card](docs/model_card.md) · [Limitations](docs/limitations.md)
* [Runbook](docs/runbook.md) · [Privacy, security, monitoring, cost, roadmap](docs/operations.md)

## Data & honesty statement
Source: *Chen, D. (2012). Online Retail II [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5CG6D*, licensed **CC BY 4.0**.
The dataset has **no inventory data**: stock on hand, lead times and costs are **simulated** with seeded,
documented assumptions and labelled SIMULATED everywhere. "Stores" are regional channels of one online retailer.

## AI-assistance disclosure
AI assistants were used for scaffolding code, tests and documentation drafts.
All code was reviewed, executed and tested; every metric in this repository is produced by the code
and can be regenerated with `scripts/run_all.sh`.
