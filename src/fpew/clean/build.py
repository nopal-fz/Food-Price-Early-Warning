"""Raw PIHPS files to one clean table: data/clean/prices.parquet.

For each (province, commodity, date) the newest fetch wins, so a revised value replaces the old one.
Survey pauses (all commodities frozen) and outliers are flagged, never silently dropped.

    uv run python -m fpew.clean.build
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from fpew.clean.parse import frozen_days, grid_to_long
from fpew.clean.schema import prices as PRICES_SCHEMA

RAW = Path("data/raw")
OUT = Path("data/clean/prices.parquet")


def load_raw(raw_dir: Path = RAW) -> pd.DataFrame:
    frames = []
    for path in sorted(raw_dir.glob("*/grid_prov*_all_*.json")):
        rec = json.loads(path.read_text(encoding="utf-8"))
        frames.append(grid_to_long(rec, province_id=int(rec["request"]["province_id"])))
    df = pd.concat(frames, ignore_index=True)
    # newest fetch wins when the same day was fetched more than once
    df = df.sort_values("fetched_at").drop_duplicates(["province_id", "commodity", "date"], keep="last")
    df["date"] = pd.to_datetime(df["date"])
    return df.sort_values(["province_id", "commodity", "date"]).reset_index(drop=True)


def flag_outliers(df: pd.DataFrame, window: int = 11, k: float = 6.0) -> pd.Series:
    """Robust z-score against a centred rolling median: |price - median| > k * 1.4826 * MAD.

    A centred window looks at future days, which is fine here: this flag cleans history for analysis
    and labels, it is never a model feature. The daily pipeline uses a trailing window instead.
    """
    def per_series(s: pd.Series) -> pd.Series:
        med = s.rolling(window, center=True, min_periods=5).median()
        mad = (s - med).abs().rolling(window, center=True, min_periods=5).median()
        scale = (1.4826 * mad).clip(lower=0.02 * med)  # floor: 2% of price, so flat series do not explode
        return (s - med).abs() > k * scale

    parts = [per_series(g["price"]) for _, g in df.groupby(["province_id", "commodity"], sort=False)]
    return pd.concat(parts).reindex(df.index).fillna(False).astype(bool)


def build(raw_dir: Path = RAW) -> pd.DataFrame:
    df = load_raw(raw_dir)
    frozen = frozen_days(df.assign(date=df["date"].dt.date))
    frozen["date"] = pd.to_datetime(frozen["date"])
    df = df.merge(frozen, on=["province_id", "date"], how="left")
    df["frozen"] = df["frozen"].fillna(False).astype(bool)
    df["outlier"] = flag_outliers(df).astype(bool)
    df["usable"] = df["price"].notna() & ~df["frozen"] & ~df["outlier"]
    df["province_id"] = df["province_id"].astype(int)
    return PRICES_SCHEMA.validate(df)


def quality_report(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby("commodity")
    return pd.DataFrame(
        {
            "rows": g.size(),
            "missing_pct": g["price"].apply(lambda s: 100 * s.isna().mean()).round(2),
            "frozen_pct": g["frozen"].mean().mul(100).round(2),
            "outlier_pct": g["outlier"].mean().mul(100).round(3),
            "usable_pct": g["usable"].mean().mul(100).round(2),
        }
    ).sort_values("usable_pct")


def main() -> None:
    df = build()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT, index=False)
    print(f"{len(df):,} baris, {df.province_id.nunique()} provinsi, {df.commodity.nunique()} komoditas, "
          f"{df.date.min():%Y-%m-%d} sampai {df.date.max():%Y-%m-%d}")
    print(quality_report(df).to_string())


if __name__ == "__main__":
    main()
