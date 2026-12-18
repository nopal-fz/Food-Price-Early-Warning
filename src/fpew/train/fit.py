"""Train the production model on all labelled history and pick the alert threshold.

The threshold is not 0.5. It is chosen on the latest rolling-origin fold so that alerts are right at least
TARGET_PRECISION of the time, because an analyst stops reading alerts that are mostly wrong.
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
from sklearn.metrics import average_precision_score, precision_recall_curve

from fpew.features.build import FEATURES
from fpew.train.evaluate import LGB_PARAMS, folds, lightgbm

FEATS = Path("data/features/features.parquet")
MODEL_DIR = Path("models")
TARGET_PRECISION = 0.5
ROUNDS = 400


def X(d: pd.DataFrame) -> pd.DataFrame:
    return d[FEATURES].assign(province_id=d["province_id"].astype("category"))


def pick_threshold(y: np.ndarray, score: np.ndarray, target: float = TARGET_PRECISION) -> tuple[float, float, float]:
    """Lowest threshold whose precision reaches the target; returns (threshold, precision, recall)."""
    prec, rec, thr = precision_recall_curve(y, score)
    ok = np.where(prec[:-1] >= target)[0]
    i = ok[0] if len(ok) else int(np.argmax(prec[:-1]))
    return float(thr[i]), float(prec[i]), float(rec[i])


def fit(df: pd.DataFrame, model_dir: Path = MODEL_DIR) -> dict:
    last = folds(df)[-1]
    s = lightgbm(last.train, last.test, rounds=ROUNDS)
    y = last.test["label"].to_numpy()
    threshold, prec, rec = pick_threshold(y, s)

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
        mlflow.log_params({**LGB_PARAMS, "rounds": ROUNDS, "target_precision": TARGET_PRECISION})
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
