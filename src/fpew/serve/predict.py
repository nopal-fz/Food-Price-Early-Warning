"""Score the latest day for every province and commodity: data/predictions/latest.parquet."""

from __future__ import annotations

import json
from pathlib import Path

import lightgbm as lgb
import pandas as pd

from fpew.features.build import DEFAULT_THRESHOLD, THRESHOLDS

MODEL_DIR = Path("models")
FEATS = Path("data/features/features.parquet")
OUT = Path("data/predictions/latest.parquet")


def load_model(model_dir: Path = MODEL_DIR) -> tuple[lgb.Booster, dict]:
    meta = json.loads((model_dir / "meta.json").read_text())
    return lgb.Booster(model_file=str(model_dir / "lgbm.txt")), meta


def score(feats: pd.DataFrame, booster: lgb.Booster, meta: dict, date: pd.Timestamp | None = None) -> pd.DataFrame:
    date = date or feats["date"].max()
    day = feats[feats["date"] == date].copy()
    X = day[meta["features"]].assign(
        commodity=pd.Categorical(day["commodity"].astype(str), categories=meta["categories"]["commodity"]),
        province_id=day["province_id"].astype("category"),
    )
    day["risk"] = booster.predict(X)
    day["alert"] = day["risk"] >= meta["threshold"]
    day["spike_threshold"] = day["commodity"].astype(str).map(THRESHOLDS).fillna(DEFAULT_THRESHOLD)
    cols = ["date", "province_id", "island", "commodity", "obs", "ret_5", "ret_20", "gap_national", "spike_threshold",
            "risk", "alert"]
    return day[cols].sort_values("risk", ascending=False).reset_index(drop=True)


def main() -> None:
    booster, meta = load_model()
    out = score(pd.read_parquet(FEATS), booster, meta)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(OUT, index=False)
    print(f"{out['date'].iloc[0]:%Y-%m-%d}: {int(out['alert'].sum())} peringatan dari {len(out)} seri")


if __name__ == "__main__":
    main()
