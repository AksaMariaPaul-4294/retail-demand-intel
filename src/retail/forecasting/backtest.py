"""Rolling-origin backtest: baselines vs LightGBM on several time-ordered folds.

For each origin o in config.forecast.backtest_origins:
    train on open days in (o - lookback, o], forecast the next 14 days, score.
No row from after the origin is ever used for training or for building features.

Outputs (artifacts/forecast/):
    backtest_predictions.parquet   every test row with actual + all forecasts
    metrics_by_fold.csv            WAPE/sMAPE/bias/MAE per model per fold
    model_comparison.csv           pooled metrics, daily and 14-day-total level
    error_by_<dim>.csv             error analysis by store/category/demand class/ABC/horizon
    feature_importance.csv, shap_global.csv
    series_error_stats.parquet     per-series forecast error std (feeds safety stock)

    python -m retail.forecasting.backtest
"""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd

from ..config import load_config
from .common import FEATURES, KEYS, TARGET, baseline_forecasts, coverage, load_features, metric_row, split
from .coldstart import evaluate_cold_start
from .models import GlobalForecaster

MODELS = ["naive", "seasonal_naive", "ma28", "lgbm_point", "lgbm_p50"]


def run():
    cfg = load_config()
    fc = cfg["forecast"]
    out = cfg.artifacts_dir() / "forecast"
    out.mkdir(parents=True, exist_ok=True)
    df = load_features(cfg)
    H, lookback = fc["horizon_days"], fc["train_lookback_days"]
    preds, imps = [], []
    last_model, last_test = None, None
    for fold, origin in enumerate(fc["backtest_origins"], start=1):
        t0 = time.time()
        tr, te = split(df, origin, H, lookback)
        model = GlobalForecaster(fc["lightgbm"], cfg["project"]["random_seed"]).fit(tr)
        p = model.predict(te)
        b = baseline_forecasts(df, te, origin)
        res = te[KEYS + ["sale_date", "category", TARGET]].copy().reset_index(drop=True)
        res = res.merge(b, on=KEYS + ["sale_date"], how="left")
        res["lgbm_point"] = p["point"].values
        res["lgbm_p50"] = p["p50"].values
        res["lgbm_p90"] = p["p90"].values
        res["fold"], res["origin"] = fold, pd.Timestamp(origin)
        res["horizon_day"] = (res.sale_date - res.origin).dt.days
        preds.append(res)
        imps.append(model.feature_importance().assign(fold=fold))
        last_model, last_test = model, te
        print(f"fold {fold} origin={origin} train={len(tr):,} test={len(te):,} "
              f"WAPE lgbm={metric_row(res[TARGET], res.lgbm_point)['wape']:.3f} "
              f"snaive={metric_row(res[TARGET], res.seasonal_naive)['wape']:.3f} ({time.time()-t0:.0f}s)")

    P = pd.concat(preds, ignore_index=True)
    P["store_id"] = P["store_id"].astype(str)
    P["category"] = P["category"].astype(str)
    prof = pd.read_parquet(cfg.artifacts_dir() / "serving" / "series_profile")[KEYS + ["demand_class"]]
    abc = pd.read_parquet(cfg.artifacts_dir() / "serving" / "04_kpi_abc_skus")[["stock_code", "abc_class"]]
    P = P.merge(prof, on=KEYS, how="left").merge(abc, on="stock_code", how="left")
    P.to_parquet(out / "backtest_predictions.parquet", index=False)

    # --------------- metrics -----------------
    rows = []
    for fold, g in P.groupby("fold"):
        for m in MODELS:
            rows.append({"fold": fold, "origin": str(g.origin.iloc[0].date()), "model": m, **metric_row(g[TARGET], g[m])})
    by_fold = pd.DataFrame(rows)
    by_fold.to_csv(out / "metrics_by_fold.csv", index=False)

    tot = P.groupby(KEYS + ["fold"], observed=True)[[TARGET] + MODELS].sum().reset_index()
    comp = []
    for m in MODELS:
        d, t = metric_row(P[TARGET], P[m]), metric_row(tot[TARGET], tot[m])
        comp.append({"model": m, "daily_wape": d["wape"], "daily_smape": d["smape"], "daily_bias": d["bias"],
                     "daily_mae": d["mae"], "total14_wape": t["wape"], "total14_bias": t["bias"],
                     "wape_std_across_folds": by_fold[by_fold.model == m].wape.std()})
    comp = pd.DataFrame(comp)
    best_base = comp[comp.model.isin(["naive", "seasonal_naive", "ma28"])].sort_values("daily_wape").iloc[0]
    comp["improvement_vs_best_baseline_pct"] = 100 * (best_base.daily_wape - comp.daily_wape) / best_base.daily_wape
    comp.to_csv(out / "model_comparison.csv", index=False)

    # --------------- error analysis -----------------
    for dim in ["store_id", "category", "demand_class", "abc_class", "horizon_day"]:
        rows = []
        for key, g in P.groupby(dim, observed=True):
            r = {dim: key, "rows": len(g), "actual_units": float(g[TARGET].sum())}
            for m in ["seasonal_naive", "lgbm_point"]:
                mr = metric_row(g[TARGET], g[m])
                r[f"{m}_wape"], r[f"{m}_bias"] = mr["wape"], mr["bias"]
            r["p90_coverage"] = coverage(g[TARGET], g["lgbm_p90"])
            rows.append(r)
        pd.DataFrame(rows).to_csv(out / f"error_by_{dim}.csv", index=False)

    # biggest absolute-error contributors (for the 'why did the forecast miss' discussion)
    P["abs_err"] = (P[TARGET] - P.lgbm_point).abs()
    top = (P.groupby(KEYS + ["category"], observed=True)
             .agg(abs_err=("abs_err", "sum"), actual=(TARGET, "sum"), forecast=("lgbm_point", "sum"))
             .sort_values("abs_err", ascending=False).head(25).reset_index())
    top["share_of_total_error"] = top.abs_err / P.abs_err.sum()
    top.to_csv(out / "top_error_series.csv", index=False)

    # --------------- explainability -----------------
    imp = pd.concat(imps).groupby("feature").gain.mean().sort_values(ascending=False).reset_index()
    imp["gain_share"] = imp.gain / imp.gain.sum()
    imp.to_csv(out / "feature_importance.csv", index=False)
    sample = last_test.sample(min(5000, len(last_test)), random_state=1)
    contrib = last_model.models["point"].predict(sample[FEATURES], pred_contrib=True)   # TreeSHAP
    shap_global = pd.DataFrame({"feature": FEATURES, "mean_abs_shap": np.abs(contrib[:, :-1]).mean(0)}) \
        .sort_values("mean_abs_shap", ascending=False)
    shap_global.to_csv(out / "shap_global.csv", index=False)

    # --------------- per-series error spread (safety stock input) -----------------
    P["err"] = P[TARGET] - P.lgbm_point
    ses = P.groupby(KEYS, observed=True).agg(err_std_daily=("err", "std"), err_mean_daily=("err", "mean"),
                                             actual_mean_daily=(TARGET, "mean"), n_test_days=("err", "size")).reset_index()
    ses.to_parquet(out / "series_error_stats.parquet", index=False)

    cold = evaluate_cold_start(cfg)
    summary = {"origins": fc["backtest_origins"], "horizon_days": H, "test_rows": int(len(P)),
               "series": int(P[KEYS].drop_duplicates().shape[0]),
               "model_comparison": comp.round(4).to_dict("records"),
               "p90_coverage": coverage(P[TARGET], P.lgbm_p90), "cold_start": cold}
    (out / "backtest_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(comp.round(4).to_string(index=False))
    print("P90 coverage:", round(summary["p90_coverage"], 3))
    print("Cold start:", json.dumps(cold, indent=1))


if __name__ == "__main__":
    run()
