"""Configuration loading and path resolution (HDFS or local)."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "config" / "config.yaml"


@dataclass
class Config:
    raw: dict

    def __getitem__(self, key):
        return self.raw[key]

    # ---------------- storage paths ----------------
    @property
    def storage_mode(self) -> str:
        return os.environ.get("RETAIL_STORAGE_MODE", self.raw["storage"]["mode"])

    def layer_path(self, layer: str, *parts: str) -> str:
        """Return a URI for a storage layer, usable by Spark."""
        st = self.raw["storage"]
        rel = st["layers"][layer]
        if self.storage_mode == "hdfs":
            base = f"{st['hdfs_uri'].rstrip('/')}{st['hdfs_base'].rstrip('/')}"
            return "/".join([base, rel, *parts])
        base = Path(os.environ.get("RETAIL_DATA_DIR", PROJECT_ROOT / st["local_base"]))
        # Explicit file:// URI so Spark never resolves local paths against HDFS (HADOOP_CONF_DIR)
        return base.joinpath(rel, *parts).resolve().as_uri()

    def local_raw_dir(self) -> Path:
        base = Path(os.environ.get("RETAIL_DATA_DIR", PROJECT_ROOT / self.raw["storage"]["local_base"]))
        return base / self.raw["storage"]["layers"]["raw"]

    def artifacts_dir(self) -> Path:
        p = Path(os.environ.get("RETAIL_ARTIFACTS_DIR", PROJECT_ROOT / self.raw["storage"]["artifacts"]))
        p.mkdir(parents=True, exist_ok=True)
        return p

    def store_of_country(self) -> dict:
        m = {}
        for store, countries in self.raw["rules"]["stores"].items():
            for c in countries:
                m[c] = store
        return m


def load_config(path: str | Path | None = None) -> Config:
    path = Path(path or os.environ.get("RETAIL_CONFIG", DEFAULT_CONFIG))
    with open(path, "r", encoding="utf-8") as fh:
        return Config(yaml.safe_load(fh))
