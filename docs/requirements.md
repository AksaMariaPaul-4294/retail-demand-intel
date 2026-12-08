# Business case & requirements

## 1. Business case

| Item | Description |
|---|---|
| **Target user** | Store / inventory manager responsible for replenishing a regional sales channel (UK, Europe, Ireland, Rest of World) of a UK online gift & homeware retailer. Secondary: category buyer, supply-chain analyst. |
| **Pain point** | Fast movers (e.g. *WHITE HANGING HEART T-LIGHT HOLDER*, seasonal Christmas lines) run out during the Sep–Nov peak, while slow movers tie up cash. Orders are placed from gut feel and last month's sales. |
| **Current workflow** | Weekly spreadsheet export of last month's sales → manager eyeballs trends → re-orders "the same as last time" plus a buffer → no view of lead times, risk or cost. |
| **Decision to improve** | *Every week (review day): which store-SKUs to order, how many units, and by which date, so that the chance of a stockout before the next delivery is ≤ 5% without excess stock.* |
| **Scope** | Daily demand forecasts (14-day horizon) for every active store × SKU; stockout risk over 7/14 days; reorder point, order quantity and order date; what-if and policy comparison; data-quality & model monitoring. |
| **Non-goals** | Pricing / markdown optimisation; supplier selection; real-time POS integration; multi-echelon (warehouse ↔ store) optimisation; promotion planning. Inventory data is **simulated** – the product demonstrates the decision logic, not a live stock system. |

### Stakeholders

| Stakeholder | Interest | How the product serves them |
|---|---|---|
| Store / inventory manager (primary) | Avoid stockouts and over-stock, save time | Morning brief, ranked reorder list, CSV download |
| Category buyer | Seasonal planning by category | Trends page, category error analysis |
| Finance | Working capital in stock, lost sales | Excess-stock value, holding cost, lost-sales estimates |
| Data/IT team | Reliable, reproducible pipeline | HDFS layers, run manifests, DQ checks, tests, runbook |
| Customers (indirect) | Product availability | Higher fill rate (policy simulator) |

## 2. Business questions (analytical)

1. Which products/stores are at highest stockout risk over 7 / 14 days? → *Stock risk* page
2. How does forecast error vary by category and store? → *Model & data health → Error analysis*
3. What is the estimated cost of excess stock or lost sales? → *Morning brief*, *Reorder actions*
4. How strong is seasonality, and which categories drive the Christmas peak? → *Demand trends* Q1–Q2
5. Which weekdays and holiday periods change demand, and how should closed days be treated? → Q3–Q4
6. Do price drops increase demand, or is the relation confounded? → Q6 (discount-day diagnostic)
7. Which replenishment policy gives the best service/cost trade-off, including under promotion and supplier-delay shocks? → *What-if & policies*
8. How should brand-new SKUs (no history) be stocked? → cold-start rule & evaluation

## 3. KPIs (≥ 8)

| # | KPI | Definition | Provenance |
|---|---|---|---|
| 1 | Revenue (30 d) & growth | Σ qty × price, last 30 days vs prior 30 | Observed |
| 2 | Units sold | Σ quantity | Observed |
| 3 | Average order value | revenue / distinct invoices | Observed |
| 4 | Return rate | returned units / sold units (C-invoices) | Observed |
| 5 | WAPE (daily & 14-day totals) | Σ\|y−ŷ\| / Σy | Predicted |
| 6 | sMAPE | mean 2\|y−ŷ\|/(\|y\|+\|ŷ\|), 0/0 = 0 | Predicted |
| 7 | Forecast bias | Σ(ŷ−y)/Σy (negative = under-forecast) | Predicted |
| 8 | P90 coverage | share of actuals ≤ P90 forecast | Predicted |
| 9 | Stock-risk rate | share of series with P(stockout in 14 d) ≥ 50% | Simulated |
| 10 | Days of supply | on-hand / (forecast per open day × 6/7) | Simulated |
| 11 | Estimated lost sales (£) | σ·L(z) × price over 14 days | Simulated |
| 12 | Excess stock value & holding cost | stock beyond S + 30 days cover, × unit cost (× 25%/yr) | Simulated |
| 13 | Reorder recommendations | count, units and £ value of ORDER NOW / this week | Simulated |
| 14 | Fill rate, stockout days (policy sim.) | units sold / demand; days with lost sales | Simulated |

## 4. Functional requirements

| ID | Requirement |
|---|---|
| FR-1 | Ingest the raw UCI file into HDFS unchanged and build bronze/silver/gold layers with one command. |
| FR-2 | Validate every row; route invalid rows to quarantine with a reason code; separate returns; remove exact duplicates; harmonise SKU/customer/country identifiers. |
| FR-3 | Produce a complete daily store × SKU grid (missing dates = 0 demand, closed days flagged) and leakage-safe time-series features with Spark. |
| FR-4 | Forecast daily demand for the next 14 days for every active store-SKU, with a P90 high-demand band and a documented cold-start rule for new SKUs. |
| FR-5 | Compare the model with naive, seasonal-naive and moving-average baselines using rolling time-based backtests. |
| FR-6 | Compute stockout probability (7/14 d), safety stock, reorder point, order quantity, order date, expected arrival, lost-sales and excess-stock estimates. |
| FR-7 | Dashboard for the store manager with filters (store, category), KPIs, trends, forecast explorer with explanations, risk view, reorder list with CSV export, what-if controls, data/model status. |
| FR-8 | Simulate replenishment policies under promotion and supplier-delay shocks and compare service and cost. |
| FR-9 | Replay transactions as a simulated stream into HDFS and process them with Spark Structured Streaming. |
| FR-10 | Cross-check pipeline numbers with independent engines (Hadoop MapReduce, Apache Pig). |

## 5. Non-functional requirements

| ID | Requirement | Evidence |
|---|---|---|
| NFR-1 Reproducibility | Same input + config → same outputs; pinned dependencies; seeded randomness; idempotent stages | `requirements.txt`, seeds in config, `test_rerun_is_idempotent` |
| NFR-2 Performance | Full pipeline ≤ 10 min on a 16 GB laptop (WSL2, driver 3 GB); dashboard page loads ≤ 5 s after cache | run manifests record step durations (~3.5 min pipeline) |
| NFR-3 Reliability | Critical DQ failures stop the run; each run writes a manifest with status, counts and errors | `quality.enforce`, `artifacts/runs/*.json` |
| NFR-4 Transparency | Every displayed figure is labelled OBSERVED / PREDICTED / SIMULATED / DERIVED | badges in UI, `label` columns |
| NFR-5 Privacy & security | No personal data in outputs; customer IDs only aggregated; no credentials in Git | see `docs/operations.md` |
| NFR-6 Maintainability | Single config file; pure, unit-tested transformation functions; ≥ 60 automated tests in CI | `tests/`, `.github/workflows/ci.yml` |

## 6. User stories & acceptance criteria

| Story | Acceptance criteria (automated in `tests/test_acceptance.py` where marked ✓) |
|---|---|
| **US-1** As a store manager, I want a 14-day forecast for each product in my store so that I can plan orders. | AC-1 ✓ every active series has 14 forecast days, non-negative, P90 ≥ forecast. AC-2 ✓ closed days forecast 0. |
| **US-2** As a store manager, I want a ranked list of what to order today so that I act on the most urgent items first. | AC-3 ✓ ORDER NOW only when the reorder point is reached within a day, with order qty > 0; list sorted by risk × lost sales; CSV export works. |
| **US-3** As a store manager, I want to see the stockout risk over 7 and 14 days so that I can expedite orders. | AC-4 ✓ risks are probabilities; 14-day risk ≥ 7-day risk. |
| **US-4** As a buyer, I want evidence the forecast beats simple rules so that I can trust it. | AC-5 ✓ LightGBM WAPE (14-day totals) < best baseline. AC-6 ✓ P90 coverage within 85–95%. |
| **US-5** As a supply-chain analyst, I want to test policies under shocks so that I choose a robust policy. | AC-7 ✓ forecast-driven policy loses less sales than static policy in every scenario. |
| **US-6** As a manager, I want to change service level / lead time / demand and see the effect immediately. | AC-8 ✓ higher service level never lowers safety stock; what-if tab recomputes KPIs. |
| **US-7** As a data engineer, I want bad data to be caught and explained, not silently dropped. | Row reconciliation bronze = silver + quarantine + duplicates passes; quarantine has reason codes. |
| **US-8** As a manager, I want to know whether the data is fresh and the pipeline healthy. | Data-status panel shows last run, DQ pass rate, stream batches. |

### Manual UAT scenarios (for the live demo)

1. Filter *Store = UK*, *Category = Seasonal & Christmas* → Morning brief KPIs and the top-10 list update.
2. Open *Forecast explorer* → choose `UK · 23084 · RABBIT NIGHT LIGHT` → history, backtest line, forecast and P90 band, SHAP drivers visible.
3. *Reorder actions* → filter supplier group C (21-day lead time) → download CSV → file opens with the same rows.
4. *What-if* → supplier delay +7 days → stock-risk rate and safety stock increase; set demand shock 0.7 → excess stock grows.
5. *Policy simulator* → scenario *combined* → forecast/P90 policies keep fill rate above static policies.
6. *Model & data health* → all critical DQ checks pass; MapReduce cross-check ✅.
