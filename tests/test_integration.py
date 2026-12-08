"""Integration: the full Spark pipeline on a small real sample, end to end, in a temp folder.

Then contract tests on the artifacts the dashboard reads, and a headless run of every
dashboard page (pipeline -> UI).
"""
import json
import os
import shutil
from pathlib import Path

import pandas as pd
import pytest

from conftest import ARTIFACTS, ROOT, needs_artifacts


@pytest.fixture(scope="module")
def pipeline_run(tmp_path_factory, spark):
    tmp = tmp_path_factory.mktemp("pipe")
    (tmp / "data" / "raw").mkdir(parents=True)
    shutil.copy(ROOT / "tests" / "data" / "sample_raw.csv", tmp / "data" / "raw" / "online_retail_II.csv")
    env = {"RETAIL_STORAGE_MODE": "local", "RETAIL_DATA_DIR": str(tmp / "data"),
           "RETAIL_ARTIFACTS_DIR": str(tmp / "artifacts")}
    old = {k: os.environ.get(k) for k in env}
    os.environ.update(env)
    from retail import pipeline
    from retail.config import load_config
    from retail.run_log import RunManifest, setup_logging
    cfg = load_config()
    m = RunManifest(cfg.artifacts_dir() / "runs", setup_logging(cfg.artifacts_dir() / "logs"))
    for st in ["bronze", "silver", "gold", "kpis"]:
        getattr(pipeline, f"stage_{st}")(spark, cfg, m)
    m.finish()
    yield cfg, m.data, tmp
    for k, v in old.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v


def test_pipeline_reconciles_every_row(pipeline_run):
    cfg, manifest, tmp = pipeline_run
    raw_n = len(pd.read_csv(tmp / "data" / "raw" / "online_retail_II.csv"))
    conform = next(s for s in manifest["steps"] if s["step"] == "silver_conform_sales")
    rec = next(c for c in conform["metrics"]["dq"] if c["check"].startswith("row_reconciliation"))
    assert rec["passed"] and rec["value"]["bronze"] == raw_n
    dedupe = next(s for s in manifest["steps"] if s["step"] == "silver_standardise_dedupe_validate")
    assert dedupe["metrics"]["exact_duplicates_removed"] >= 3          # the 3 planted duplicates
    assert dedupe["metrics"]["by_reason"].get("BAD_QUANTITY", 0) >= 1  # the planted 'abc' quantity


def test_inconsistent_sku_codes_are_merged(pipeline_run):
    cfg, _, _ = pipeline_run
    s = pd.read_parquet(cfg.layer_path("silver", "sales"))
    assert not s.stock_code.str.contains(r"[a-z\s]").any()


def test_gold_and_serving_outputs(pipeline_run):
    cfg, manifest, _ = pipeline_run
    g = pd.read_parquet(cfg.layer_path("gold", "daily_store_sku"))
    assert not g.duplicated(["store_id", "stock_code", "sale_date"]).any()
    assert set(g.store_id.unique()) <= {"UK", "EU", "IE", "ROW"}
    serving = cfg.artifacts_dir() / "serving"
    for name in ["01_kpi_store_month", "04_kpi_abc_skus", "series_profile", "daily_store_sku_recent"]:
        assert (serving / name).exists(), name
    f = pd.read_parquet(cfg.artifacts_dir() / "features")
    assert (f.is_future == 1).any()                                     # operational rows appended
    assert f[f.is_future == 1].qty_demand.isna().all()                  # future demand is unknown
    assert manifest["status"] == "SUCCESS"


def test_rerun_is_idempotent(pipeline_run, spark):
    cfg, _, _ = pipeline_run
    from retail import pipeline
    from retail.run_log import RunManifest, setup_logging
    before = len(pd.read_parquet(cfg.layer_path("silver", "sales")))
    m = RunManifest(cfg.artifacts_dir() / "runs", setup_logging(cfg.artifacts_dir() / "logs"))
    pipeline.stage_silver(spark, cfg, m)
    assert len(pd.read_parquet(cfg.layer_path("silver", "sales"))) == before


# ---------- contracts on the real artifacts consumed by the dashboard ----------
@needs_artifacts
def test_ui_artifact_contracts():
    rec = pd.read_parquet(ARTIFACTS / "inventory" / "recommendations.parquet")
    for c in ["store_id", "stock_code", "stockout_risk_7d", "stockout_risk_14d", "order_qty", "reorder_date",
              "action", "est_lost_sales_gbp_14d", "days_of_supply"]:
        assert c in rec.columns, c
    fc = pd.read_parquet(ARTIFACTS / "forecast" / "operational_forecast.parquet")
    assert {"forecast", "p50", "p90", "method", "label"} <= set(fc.columns)
    assert (fc.label == "PREDICTED").all()
    master = pd.read_parquet(ARTIFACTS / "inventory" / "inventory_master.parquet")
    assert (master.inventory_label == "SIMULATED").all()


@needs_artifacts
def test_every_dashboard_page_renders():
    from streamlit.testing.v1 import AppTest
    pages = ["Morning brief", "Demand trends", "Forecast explorer", "Stock risk", "Reorder actions",
             "What-if & policies", "Model & data health"]
    for p in pages:
        at = AppTest.from_file(str(ROOT / "app" / "streamlit_app.py"), default_timeout=300)
        at.run()
        at.sidebar.radio[0].set_value(p).run()
        assert not at.exception, f"{p}: {[e.value for e in at.exception]}"
