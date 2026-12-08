"""Run manifest + logging: every pipeline run writes a JSON record of what happened.

The manifest is the evidence for reproducibility and fault handling: row counts in
and out of every step, rejected rows by reason, durations, and pass/fail status.
"""
from __future__ import annotations

import json
import logging
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path


def setup_logging(log_dir: Path) -> logging.Logger:
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("retail")
    if logger.handlers:
        return logger
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s", "%Y-%m-%d %H:%M:%S")
    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    fh = logging.FileHandler(log_dir / "pipeline.log", encoding="utf-8")
    fh.setFormatter(fmt)
    logger.addHandler(sh)
    logger.addHandler(fh)
    return logger


class RunManifest:
    def __init__(self, out_dir: Path, logger: logging.Logger):
        self.out_dir = out_dir
        self.logger = logger
        self.data = {
            "run_id": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:6],
            "started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "steps": [],
            "status": "RUNNING",
        }

    @contextmanager
    def step(self, name: str):
        rec = {"step": name, "status": "RUNNING", "metrics": {}}
        self.data["steps"].append(rec)
        t0 = time.time()
        self.logger.info("START %s", name)
        try:
            yield rec["metrics"]
            rec["status"] = "OK"
        except Exception as exc:  # recorded, then re-raised -> run is marked FAILED
            rec["status"] = "FAILED"
            rec["error"] = f"{type(exc).__name__}: {exc}"
            self.logger.error("FAILED %s: %s", name, exc)
            raise
        finally:
            rec["seconds"] = round(time.time() - t0, 2)
            self.logger.info("END   %s [%s] %.1fs %s", name, rec["status"], rec["seconds"], rec["metrics"])

    def finish(self, status: str = "SUCCESS") -> Path:
        self.data["status"] = status
        self.data["finished_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        self.out_dir.mkdir(parents=True, exist_ok=True)
        path = self.out_dir / f"run_{self.data['run_id']}.json"
        path.write_text(json.dumps(self.data, indent=2, default=str))
        (self.out_dir / "latest_run.json").write_text(json.dumps(self.data, indent=2, default=str))
        return path
