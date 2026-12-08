# Model card — Store-SKU daily demand forecaster

## Overview
| Item | Value |
|---|---|
| Task | Forecast daily units demanded for each store × SKU, 1–14 days ahead |
| Production model | LightGBM global gradient-boosting model, **Tweedie** objective (variance power 1.3), 400 trees |
| Uncertainty | Separate LightGBM **quantile** models for P50 and P90 (non-crossing enforced) |
| Comparators | Naive (last value), seasonal-naive (same weekday, last week before origin), 28-day moving average, Spark MLlib GBT and Random Forest |
| Scope | 3,495 store-SKU series with ≥ 30 sale days before the first backtest origin; other active series use fallback rules (below) |
| Training window | 400 days before each origin, open days only |

## Features (all known at the forecast origin)
Every lag and rolling window ends **≥ 14 days before the target date**, so a single model can predict all 14 days of the horizon without ever using data after the origin (no recursive forecasting, no leakage).

| Group | Features |
|---|---|
| Lags (weekday-aligned) | `lag_14`, `lag_21`, `lag_28`, `lag_35`, `lag_42`, `lag_364` (same weekday last year) |
| Rolling stats (ending t−14) | mean 7/28/91 days, std 28, max 28, share of non-zero days 28, median price 28 |
| Calendar | day of week, month, week of year, day of month, days to Christmas, bank holiday |
| Series | store, category, series age |

Excluded on purpose: same-day price / discount flag (realised price is only known after the sale and is driven by order size → leakage and reverse causality); customer counts (not known in advance).

## Evaluation — rolling-origin backtest
4 origins (14 Oct, 28 Oct, 11 Nov, 25 Nov 2011) × 14 days × 3,495 series = 167,760 scored series-days.

| Model | Daily WAPE | 14-day-total WAPE | Bias | Notes |
|---|---|---|---|---|
| Naive | 117.9% | 96.8% | −15.1% | |
| Seasonal naive | 121.1% | 67.4% | −6.9% | |
| Moving average 28 | 103.4% | 57.1% | −6.7% | best baseline |
| **LightGBM (Tweedie)** | **98.3%** | **51.6%** | −13.0% | **production**; 9.6% lower 14-day WAPE than best baseline, most stable across folds (std 5.0 pts) |
| LightGBM P50 | 85.6% | 69.3% | −65.7% | lowest daily WAPE but strongly biased low → would under-order |
| Spark MLlib GBT | 111.8% | 59.5% | +2.4% | squared-error loss, 50% sample |
| Spark MLlib RF | 107.5% | 58.0% | −1.7% | |

* **P90 coverage: 91.5%** (target 90%) — the high-demand band is well calibrated, overall and in every store/category (89.8–92.8%).
* **Why daily WAPE is ~100%:** 92% of modelled series are *lumpy* or *intermittent* (most days 0–2 units, occasional bulk orders). Ordering decisions cover 1–4 weeks, so the **14-day total** error is the decision-relevant metric.
* **sMAPE** is reported but misleading for intermittent demand: a forecast of 0.3 on a zero day scores 200%, so it rewards models that predict exact zeros.
* **Why MLlib is weaker:** Spark's GBT only offers squared-error loss, which chases the rare huge bulk orders; LightGBM's Tweedie loss is designed for non-negative, zero-inflated counts. MLlib is kept to show distributed training on data that never leaves Spark.

### Error analysis
* **By store:** UK 94.7% daily WAPE (LightGBM) vs 116.8% seasonal-naive; EU 142% (sparser, burstier B2B orders); IE/ROW tiny volumes – unreliable.
* **By category:** best for *Seasonal & Christmas* (78.3%) — the model learns the pre-Christmas ramp from `lag_364` and `days_to_xmas`; worst for *Toys & Kids* and *Stationery* (~111%).
* **By demand class:** erratic 80%, lumpy 104%, intermittent 139%.
* **Bias:** −13% overall (under-forecast) concentrated in the Nov peak where demand grows faster than the 14-day-lagged features can see → mitigated in ordering by the P90 band / safety stock.
* **Largest misses:** single bulk orders (hundreds–thousands of units) that no history predicts; listed in `artifacts/forecast/top_error_series.csv`.

### Explainability
Global TreeSHAP (last fold): 91-day mean, 28-day mean, 7-day mean, day of week, reference price, category, series age, same-weekday-last-year. Per-series drivers are shown in the dashboard's *Forecast explorer*.

## Cold-start rule (new SKUs)
| Situation | Method |
|---|---|
| ≥ 30 sale days | LightGBM |
| Launched < 30 days ago | **Launch prior**: mean first-14-open-day demand of SKUs of the same category & store launched in the previous 365 days (fallback: store, then global) |
| Older but sparse | 28-open-day moving average |

Evaluation on 1,356 launches (Jul–Nov 2011) with priors from earlier launches: mean prior bias **−1.2%** (portfolio volume right) but per-SKU WAPE 103.5%; the median prior has lower WAPE (89.9%) but −55% bias. The mean is chosen because the initial order must get total volume right; per-SKU accuracy for new items is inherently low, so we recommend small initial orders + switching to the model after 30 sale days.

## Intended use & limits
* Intended: weekly replenishment decision support for a human manager. Not for automatic ordering without review.
* Not validated beyond Dec 2011 or for other retailers; retrain at least monthly; monitor WAPE and P90 coverage per fold (dashboard).
* Demand is censored by past stockouts → true demand may be higher than the model learns.
* Promotions are not modelled (no promo data); unplanned promotions appear as shocks — see policy simulator.

## Reproducibility
`python -m retail.forecasting.backtest` (seed 42) → `artifacts/forecast/*`; `python -m retail.forecasting.mllib_model`; `python -m retail.forecasting.operational`.
