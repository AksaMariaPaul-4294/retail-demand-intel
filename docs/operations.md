# Operational readiness: privacy, security, responsible use, cost, roadmap

## Privacy & security
| Topic | Design decision |
|---|---|
| Personal data | Source contains a pseudonymous `Customer ID` and country; no names, addresses, emails or payment data. Customer IDs are used only for aggregate counts (distinct customers, AOV). No customer-level output is exported or shown. |
| Data minimisation | Serving layer (what the UI reads) contains no customer IDs at all. |
| Credentials | None needed (public data, local HDFS). `.gitignore` excludes `data/`, `artifacts/`, `.env`, keys. |
| Access control (production) | HDFS permissions per layer (raw = read-only for analysts; write only for the pipeline user); Kerberos on a real cluster; dashboard behind company SSO. |
| AI tools | Only public, non-personal data and code were shared with AI assistants. |
| Licence | CC BY 4.0 → attribution in README, dataset card and report. |

## Responsible use
* Forecasts and risks are **decision support**; the manager confirms every order (human in the loop).
* The UI separates OBSERVED / PREDICTED / SIMULATED / DERIVED values so simulated stock is never mistaken for fact.
* Known biases (UK-dominated, wholesale-heavy, censored demand) are listed on the dashboard's *Limitations* tab.
* No ROI claim is made from simulated inventory; policy results are labelled directional.

## Monitoring plan (production)
| Signal | Threshold | Action |
|---|---|---|
| Critical DQ check fails | any | stop run, alert data team |
| Row volume vs 4-week average | ±40% | warn (possible feed issue) |
| Weekly 14-day WAPE | > 1.2 × backtest level for 2 weeks | retrain / investigate |
| P90 coverage | outside 85–95% | recalibrate quantile model |
| Forecast bias | beyond ±20% | review safety stock |
| Stream batch latency | > 60 s | scale or alert |

## Compute & cost estimate
| Setting | Resources | Cost |
|---|---|---|
| This project (laptop) | WSL2 8 GB, 4 cores; full run ≈ 15 min (pipeline 3.5 min, backtest 4, MLlib 6, operational 3); data 300 MB | £0 |
| Small production (1 retailer, ~5k SKUs × 50 stores, nightly) | ≈ 50 M grid rows/day; 1 driver + 3 workers (4 vCPU/16 GB) for ~20 min nightly + weekly retrain | ≈ US$0.8–1.5 per run on managed Spark spot/on-demand ≈ US$30–50/month compute + < US$10/month storage for 1 TB Parquet (object storage list prices, indicative) |
| Scaling path | Same code: HDFS → S3/ADLS, `local[4]` → YARN/Kubernetes, partition by store & date | linear in rows; LightGBM can be replaced by distributed LightGBM (SynapseML) or per-store models |

## Roadmap
1. **Real inventory feed** (stock on hand, on-order, actual lead times) → replace simulation; measure realised fill rate.
2. **Promotion & price calendar** as planned (known-in-advance) features.
3. **Hierarchical reconciliation** (SKU → category → store totals) and intermittent-demand models (Croston/TSB) for slow movers.
4. **Probabilistic inventory**: use the full predictive distribution (quantile ensemble) instead of the Normal approximation.
5. **Production streaming**: Kafka topic for POS events, Structured Streaming with watermarks, intraday risk alerts.
6. **Automated retraining & model registry** (MLflow) with champion/challenger and drift detection.
7. **Multi-echelon optimisation** (warehouse ↔ channels) and supplier MOQ / case-pack constraints.
