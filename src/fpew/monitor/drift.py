"""Feature drift (PSI) of the last N working days against the model's training reference, plus a
retrain decision. PSI is computed in-house (ten quantile bins from the reference) instead of pulling in a
full monitoring stack; the report is a small JSON the dashboard and API can read.

Rule of thumb used here: PSI < 0.1 stable, 0.1 to 0.25 watch, > 0.25 drifted.
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

MODEL_DIR = Path("models")
FEATS = Path("data/features/features.parquet")
REPORT = Path("reports/drift.json")
# calendar features move by construction (days to Christmas is small every December), so they are not drift
SKIP = {"commodity", "province_id", "month", "days_to_idulfitri", "days_to_iduladha", "days_to_natal"}


def psi(ref: pd.Series, cur: pd.Series, bins: int = 10, eps: float = 1e-4) -> float:
    ref, cur = ref.dropna().to_numpy(), cur.dropna().to_numpy()
    if len(ref) < 50 or len(cur) < 20:
        return float("nan")
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    p = np.histogram(ref, edges)[0] / len(ref) + eps
    q = np.histogram(cur, edges)[0] / len(cur) + eps
    return float(np.sum((q - p) * np.log(q / p)))


def report(feats: pd.DataFrame, reference: pd.DataFrame, meta: dict, days: int = 20) -> dict:
    recent_dates = sorted(feats["date"].unique())[-days:]
    cur = feats[feats["date"].isin(recent_dates)]
    scores = {c: psi(reference[c], cur[c]) for c in reference.columns if c not in SKIP}
    drifted = sorted(c for c, v in scores.items() if v > 0.25)
    age = (pd.Timestamp(cur["date"].max()) - pd.Timestamp(meta["trained_through"])).days
    reasons = []
    if len(drifted) >= 3:
        reasons.append(f"{len(drifted)} fitur drift (PSI > 0.25)")
    if age > 120:
        reasons.append(f"model berumur {age} hari")
    return {
        "checked_at": str(date.today()),
        "window": [str(pd.Timestamp(recent_dates[0]).date()), str(pd.Timestamp(recent_dates[-1]).date())],
        "psi": {k: round(v, 4) for k, v in sorted(scores.items(), key=lambda kv: -np.nan_to_num(kv[1]))},
        "drifted": drifted,
        "model_age_days": age,
        "retrain": bool(reasons),
        "reasons": reasons,
    }


def main() -> dict:
    meta = json.loads((MODEL_DIR / "meta.json").read_text())
    rep = report(pd.read_parquet(FEATS), pd.read_parquet(MODEL_DIR / "reference.parquet"), meta)
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(rep, indent=2))
    print(json.dumps({k: rep[k] for k in ("window", "drifted", "model_age_days", "retrain", "reasons")}, indent=2))
    return rep


if __name__ == "__main__":
    main()
