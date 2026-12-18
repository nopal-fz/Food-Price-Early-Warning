"""Train the production model on all labelled history and pick the alert threshold.

The threshold is not 0.5. It is set on the latest rolling-origin fold so that the system raises about
ALERTS_PER_DAY alerts on an average day across all provinces and commodities: a reading budget for an analyst,
not a probability cut-off. Precision and recall at that threshold are stored next to the model.
Runs are logged to MLflow (sqlite:///mlflow.db by default, MLFLOW_TRACKING_URI to change).

    uv run python -m fpew.train.fit
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path

import lightgbm as lgb
import mlflow
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from fpew.features.build import FEATURES
from fpew.train.evaluate import LGB_PARAMS, folds, lightgbm

FEATS = Path("data/features/features.parquet")
MODEL_DIR = Path("models")
ALERTS_PER_DAY = 10
ROUNDS = 400


def X(d: pd.DataFrame) -> pd.DataFrame:
    return d[FEATURES].assign(province_id=d["province_id"].astype("category"))


def pick_threshold(y: np.ndarray, score: np.ndarray, n_days: int, per_day: float = ALERTS_PER_DAY) -> tuple[float, float, float]:
    """Threshold that yields about per_day * n_days alerts; returns (threshold, precision, recall)."""
    k = int(min(len(score), max(1, per_day * n_days)))
    threshold = float(np.sort(score)[::-1][k - 1])
    flagged = score >= threshold
    hits = float(y[flagged].sum())
    return threshold, hits / max(flagged.sum(), 1), hits / max(y.sum(), 1)


def fit(df: pd.DataFrame, model_dir: Path = MODEL_DIR) -> dict:
    last = folds(df)[-1]
    s = lightgbm(last.train, last.test, rounds=ROUNDS)
    y = last.test["label"].to_numpy()
    threshold, prec, rec = pick_threshold(y, s, n_days=last.test["date"].nunique())

    data = df[df["label"].notna()]
    booster = lgb.train(LGB_PARAMS, lgb.Dataset(X(data), data["label"]), num_boost_round=ROUNDS)
    model_dir.mkdir(parents=True, exist_ok=True)
    booster.save_model(str(model_dir / "lgbm.txt"))
    meta = {
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "trained_through": str(data["date"].max().date()),
        "rows": int(len(data)),
        "features": FEATURES,
        "categories": {c: sorted(map(str, df[c].astype(str).unique())) for c in ("commodity",)},
        "threshold": threshold,
        "validation": {"year": last.year, "pr_auc": float(average_precision_score(y, s)),
                       "precision_at_threshold": prec, "recall_at_threshold": rec},
    }
    (model_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    # reference distribution for drift checks: the feature values the model was trained on, last year only
    data[data["date"] >= data["date"].max() - pd.Timedelta(days=365)][FEATURES].to_parquet(model_dir / "reference.parquet")

    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    mlflow.set_experiment("fpew")
    with mlflow.start_run(run_name=f"fit-{meta['trained_through']}"):
        mlflow.log_params({**LGB_PARAMS, "rounds": ROUNDS, "alerts_per_day": ALERTS_PER_DAY})
        mlflow.log_metrics({k: v for k, v in meta["validation"].items() if k != "year"} | {"threshold": threshold})
        mlflow.log_artifacts(str(model_dir), artifact_path="model")
    return meta


def main() -> None:
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    os.environ.setdefault("DO_NOT_TRACK", "true")  # MLflow telemetry off
    meta = fit(pd.read_parquet(FEATS))
    print(json.dumps(meta["validation"] | {"threshold": meta["threshold"]}, indent=2))


if __name__ == "__main__":
    main()
