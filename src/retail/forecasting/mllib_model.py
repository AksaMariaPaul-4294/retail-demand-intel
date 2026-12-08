"""Distributed model with Spark MLlib (Unit 5: MLlib) on the gold feature layer.

Same features, same time-based folds as the LightGBM backtest, so the numbers are
directly comparable. GBTRegressor and RandomForestRegressor are trained with a Spark
ML Pipeline (StringIndexer -> VectorAssembler -> regressor) on data that never
leaves Spark, i.e. this scales to datasets that do not fit in pandas.

    python -m retail.forecasting.mllib_model
Output: artifacts/forecast/mllib_metrics.csv (+ appended to model_comparison.csv)
"""
from __future__ import annotations

import json
import time

import pandas as pd
from pyspark.ml import Pipeline
from pyspark.ml.feature import StringIndexer, VectorAssembler
from pyspark.ml.regression import GBTRegressor, RandomForestRegressor
from pyspark.sql import functions as F

from ..config import load_config
from ..spark_session import get_spark
from .common import NUMERIC_FEATURES, metric_row


def build_pipeline(regressor) -> Pipeline:
    idx = [StringIndexer(inputCol=c, outputCol=f"{c}_idx", handleInvalid="keep") for c in ["store_id", "category"]]
    vec = VectorAssembler(inputCols=NUMERIC_FEATURES + ["store_id_idx", "category_idx"],
                          outputCol="features", handleInvalid="keep")
    return Pipeline(stages=[*idx, vec, regressor])


def run():
    cfg = load_config()
    fc, ml = cfg["forecast"], cfg["forecast"]["mllib"]
    H, lookback = fc["horizon_days"], fc["train_lookback_days"]
    spark = get_spark(cfg, "mllib")
    feats = (spark.read.parquet(cfg.layer_path("gold", "features"))
             .withColumn("label", F.col("qty_demand").cast("double"))
             .fillna(-1.0, subset=NUMERIC_FEATURES))       # trees: -1 = 'not available yet'
    rows, preds_all = [], []
    origins = fc["backtest_origins"]
    for fold, origin in enumerate(origins, start=1):
        o = F.lit(origin).cast("date")
        train = feats.filter((F.col("sale_date") <= o) & (F.col("sale_date") > F.date_sub(o, lookback))
                             & (F.col("is_open") == 1) & (F.col("is_future") == 0)) \
                     .sample(fraction=ml["train_sample_fraction"], seed=cfg["project"]["random_seed"])
        test = feats.filter((F.col("sale_date") > o) & (F.col("sale_date") <= F.date_add(o, H)) & (F.col("is_open") == 1))
        for name, reg in [
            ("mllib_gbt", GBTRegressor(maxIter=ml["max_iter"], maxDepth=ml["max_depth"], stepSize=0.1,
                                       subsamplingRate=0.8, seed=42, maxBins=64)),
            ("mllib_rf", RandomForestRegressor(numTrees=60, maxDepth=ml["max_depth"] + 2, subsamplingRate=0.8,
                                               featureSubsetStrategy="onethird", seed=42, maxBins=64)),
        ]:
            t0 = time.time()
            model = build_pipeline(reg).fit(train)
            p = (model.transform(test)
                 .withColumn("prediction", F.greatest(F.col("prediction"), F.lit(0.0)))
                 .select("store_id", "stock_code", "sale_date", "qty_demand", "prediction").toPandas())
            secs = round(time.time() - t0, 1)
            m = metric_row(p.qty_demand, p.prediction)
            tot = p.groupby(["store_id", "stock_code"])[["qty_demand", "prediction"]].sum()
            t = metric_row(tot.qty_demand, tot.prediction)
            rows.append({"fold": fold, "origin": origin, "model": name, **m, "total14_wape": t["wape"],
                         "train_seconds": secs})
            print(f"fold {fold} {name}: daily WAPE={m['wape']:.3f} 14d-total WAPE={t['wape']:.3f} ({secs}s)")
            if fold == len(origins) and name == "mllib_gbt":
                imp = model.stages[-1].featureImportances.toArray()
                names = NUMERIC_FEATURES + ["store_id", "category"]
                pd.DataFrame({"feature": names, "importance": imp}).sort_values("importance", ascending=False) \
                  .to_csv(cfg.artifacts_dir() / "forecast" / "mllib_gbt_feature_importance.csv", index=False)
    spark.stop()
    out = cfg.artifacts_dir() / "forecast"
    res = pd.DataFrame(rows)
    res.to_csv(out / "mllib_metrics.csv", index=False)
    pooled = res.groupby("model").agg(daily_wape=("wape", "mean"), daily_smape=("smape", "mean"),
                                      daily_bias=("bias", "mean"), daily_mae=("mae", "mean"),
                                      total14_wape=("total14_wape", "mean"),
                                      wape_std_across_folds=("wape", "std"),
                                      train_seconds=("train_seconds", "mean")).reset_index()
    comp = pd.read_csv(out / "model_comparison.csv")
    comp = comp[~comp.model.str.startswith("mllib")]
    best = comp[comp.model.isin(["naive", "seasonal_naive", "ma28"])].daily_wape.min()
    pooled["improvement_vs_best_baseline_pct"] = 100 * (best - pooled.daily_wape) / best
    pd.concat([comp, pooled], ignore_index=True).to_csv(out / "model_comparison.csv", index=False)
    print(pooled.round(4).to_string(index=False))
    (out / "mllib_summary.json").write_text(json.dumps(pooled.round(4).to_dict("records"), indent=2))


if __name__ == "__main__":
    run()
