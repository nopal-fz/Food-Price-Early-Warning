"""Rolling-origin evaluation: train on every year before Y, test on year Y.

An embargo drops the last HORIZON working days before the test year from training, because their labels
look into the test year. Every model sees exactly the same folds.

    uv run python -m fpew.train.evaluate
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from fpew.features.build import FEATURES, HORIZON

FEATS = Path("data/features/features.parquet")
REPORT = Path("reports/evaluation.json")
NUMERIC = [f for f in FEATURES if f not in ("commodity", "province_id")]


@dataclass
class Fold:
    year: int
    train: pd.DataFrame
    test: pd.DataFrame


def folds(df: pd.DataFrame, first_test_year: int = 2021) -> list[Fold]:
    df = df[df["label"].notna()]
    out = []
    for year in sorted(df["date"].dt.year.unique()):
        if year < first_test_year:
            continue
        start = pd.Timestamp(f"{year}-01-01")
        cutoff = start - pd.tseries.offsets.BDay(HORIZON)
        train = df[df["date"] < cutoff]
        test = df[(df["date"] >= start) & (df["date"] < pd.Timestamp(f"{year + 1}-01-01"))]
        if len(test) and train["label"].sum() > 0:
            out.append(Fold(int(year), train, test))
    return out


# --- models: each takes (train, test) and returns a risk score for test rows -------------------------

def momentum(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    """No learning: recent 5-day rise is the score. The bar any model has to clear."""
    return test["ret_5"].fillna(0).to_numpy()


def seasonal(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    """Historical spike rate for the same commodity, province and month."""
    rate = train.groupby(["commodity", "province_id", "month"], observed=True)["label"].mean()
    keys = pd.MultiIndex.from_frame(test[["commodity", "province_id", "month"]])
    base = train["label"].mean()
    return rate.reindex(keys).fillna(base).to_numpy()


def logistic(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    def X(d):
        x = d[NUMERIC].copy()
        return x.fillna(x.median(numeric_only=True)).fillna(0)
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced"))
    model.fit(X(train), train["label"])
    return model.predict_proba(X(test))[:, 1]


LGB_PARAMS = dict(
    objective="binary", learning_rate=0.05, num_leaves=31, min_child_samples=200,
    feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1, seed=7,
)


def lightgbm(train: pd.DataFrame, test: pd.DataFrame, features: list[str] = FEATURES, rounds: int = 400) -> np.ndarray:
    X = lambda d: d[features].assign(province_id=d["province_id"].astype("category")) if "province_id" in features else d[features]
    booster = lgb.train(LGB_PARAMS, lgb.Dataset(X(train), train["label"]), num_boost_round=rounds)
    return booster.predict(X(test))


MODELS: dict[str, Callable] = {"momentum": momentum, "seasonal": seasonal, "logistic": logistic, "lightgbm": lightgbm}


# --- metrics ------------------------------------------------------------------------------------------

def recall_at_alerts(y: np.ndarray, score: np.ndarray, alerts_per_day: float, n_days: int) -> tuple[float, float]:
    """Operational metric: if analysts can read k alerts a day, what share of spikes do they see, and how
    many of those alerts are real? Uses a global top-k over the test year."""
    k = max(1, int(alerts_per_day * n_days))
    top = np.argsort(-score)[:k]
    hits = y[top].sum()
    return float(hits / max(y.sum(), 1)), float(hits / k)


def evaluate(df: pd.DataFrame, models: dict[str, Callable] = MODELS) -> pd.DataFrame:
    rows = []
    for fold in folds(df):
        y = fold.test["label"].to_numpy()
        n_days = fold.test["date"].nunique()
        for name, fn in models.items():
            s = fn(fold.train, fold.test)
            rec, prec = recall_at_alerts(y, s, alerts_per_day=20, n_days=n_days)
            rows.append({
                "year": fold.year, "model": name, "n_test": len(y), "spike_rate": float(y.mean()),
                "pr_auc": float(average_precision_score(y, s)), "recall_at_20": rec, "precision_at_20": prec,
            })
            print(f"{fold.year} {name:9s} PR-AUC {rows[-1]['pr_auc']:.3f}  recall@20/hari {rec:.2f}  presisi {prec:.2f}")
    return pd.DataFrame(rows)


def main() -> None:
    df = pd.read_parquet(FEATS)
    res = evaluate(df)
    summary = res.groupby("model")[["pr_auc", "recall_at_20", "precision_at_20"]].mean().round(3)
    print(summary.sort_values("pr_auc", ascending=False).to_string())
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps({"per_fold": res.to_dict("records"), "mean": summary.reset_index().to_dict("records")}, indent=2))


if __name__ == "__main__":
    main()
