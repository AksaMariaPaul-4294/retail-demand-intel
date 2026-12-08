"""LightGBM global model: one model across all store-SKU series.

Three models are fitted on the same features:
  * point  : Tweedie objective (suits many-zeros, right-skewed sales counts)
  * p50    : quantile 0.5  (median forecast)
  * p90    : quantile 0.9  (high-demand scenario, used for stock-risk bands)
"""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd

from .common import CATEGORICAL_FEATURES, FEATURES, TARGET


def _params(cfg_lgb: dict, seed: int) -> dict:
    return dict(n_estimators=cfg_lgb["n_estimators"], learning_rate=cfg_lgb["learning_rate"],
                num_leaves=cfg_lgb["num_leaves"], min_child_samples=cfg_lgb["min_child_samples"],
                subsample=cfg_lgb["subsample"], subsample_freq=1, colsample_bytree=cfg_lgb["colsample_bytree"],
                random_state=seed, n_jobs=-1, verbose=-1)


class GlobalForecaster:
    def __init__(self, cfg_lgb: dict, seed: int = 42, quantiles=(0.5, 0.9)):
        self.cfg_lgb, self.seed, self.quantiles = cfg_lgb, seed, quantiles
        self.models: dict[str, lgb.LGBMRegressor] = {}

    def fit(self, train: pd.DataFrame) -> "GlobalForecaster":
        X, y = train[FEATURES], train[TARGET].astype(float)
        base = _params(self.cfg_lgb, self.seed)
        m = lgb.LGBMRegressor(objective="tweedie", tweedie_variance_power=1.3, **base)
        m.fit(X, y, categorical_feature=CATEGORICAL_FEATURES)
        self.models["point"] = m
        for q in self.quantiles:
            mq = lgb.LGBMRegressor(objective="quantile", alpha=q, **{**base, "n_estimators": base["n_estimators"] // 2})
            mq.fit(X, y, categorical_feature=CATEGORICAL_FEATURES)
            self.models[f"p{int(q * 100)}"] = mq
        return self

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame(index=df.index)
        for name, m in self.models.items():
            out[name] = np.clip(m.predict(df[FEATURES]), 0, None)
        if "p90" in out and "p50" in out:            # enforce non-crossing quantiles
            out["p90"] = np.maximum(out["p90"], np.maximum(out["p50"], out["point"]))
        # closed days have zero demand by definition
        if "is_open" in df:
            out.loc[df["is_open"] == 0, :] = 0.0
        return out

    def feature_importance(self) -> pd.DataFrame:
        m = self.models["point"]
        return (pd.DataFrame({"feature": FEATURES, "gain": m.booster_.feature_importance("gain")})
                .sort_values("gain", ascending=False).reset_index(drop=True))
