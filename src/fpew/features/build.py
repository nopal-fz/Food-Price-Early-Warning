"""Features and labels, one row per (province, commodity, working day).

Every feature for day t uses only data published up to day t. tests/test_features.py checks this
by changing the future and asserting that past features stay the same.

    uv run python -m fpew.features.build
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

CLEAN = Path("data/clean/prices.parquet")
OUT = Path("data/features/features.parquet")
HORIZON = 10  # working days, about 14 calendar days

# What counts as a spike depends on the commodity. A flat 10% made chili "spike" on 28% of days and rice on
# 0.1%, so an alert list would be all chili noise and never rice. Each threshold is the 95th percentile of
# 10-working-day changes over 2018-2020 (data no test fold sees), rounded to 5 points, with a 5% floor.
THRESHOLDS = {
    "Cabai Merah Keriting": 0.35,
    "Cabai Rawit Merah": 0.45,
    "Bawang Merah Ukuran Sedang": 0.20,
    "Bawang Putih Ukuran Sedang": 0.20,
    "Beras Kualitas Medium I": 0.05,
    "Daging Ayam Ras Segar": 0.15,
    "Telur Ayam Ras Segar": 0.10,
    "Minyak Goreng Curah": 0.05,
}
DEFAULT_THRESHOLD = 0.10

COMMODITIES = [
    "Cabai Merah Keriting",
    "Cabai Rawit Merah",
    "Bawang Merah Ukuran Sedang",
    "Bawang Putih Ukuran Sedang",
    "Beras Kualitas Medium I",
    "Daging Ayam Ras Segar",
    "Telur Ayam Ras Segar",
    "Minyak Goreng Curah",
]

# Idulfitri and Iduladha (government calendar, first day). Natal is 25 December every year.
IDULFITRI = ["2018-06-15", "2019-06-05", "2020-05-24", "2021-05-13", "2022-05-02", "2023-04-22", "2024-04-10",
             "2025-03-31", "2026-03-20", "2027-03-10"]
IDULADHA = ["2018-08-22", "2019-08-11", "2020-07-31", "2021-07-20", "2022-07-10", "2023-06-29", "2024-06-17",
            "2025-06-06", "2026-05-27", "2027-05-17"]

# Province ids from PIHPS GetRefProvince, grouped by island for the neighbour feature.
ISLAND = {
    **{p: "sumatera" for p in (1, 2, 3, 4, 5, 6, 7, 8, 9, 10)},
    **{p: "jawa" for p in (11, 12, 13, 14, 15, 16)},
    **{p: "balinusra" for p in (17, 18, 19)},
    **{p: "kalimantan" for p in (20, 21, 22, 23, 24)},
    **{p: "sulawesi" for p in (25, 26, 27, 28, 29, 30)},
    **{p: "malukupapua" for p in (31, 32, 33, 34)},
}

# Model inputs. Own-series momentum (ret_*, dist_ma20, vol_20, max_ret_5_60) and unusable_last_20 are still
# computed (cross-section features and the dashboard use them) but are not fed to the model: dropping them was
# neutral on the 2021-2023 folds and better on 2024-2026 (scripts/ablation.py, reports/ablation.json).
ALL_FEATURES = [
    "ret_1", "ret_5", "ret_10", "ret_20", "dist_ma20", "vol_20", "max_ret_5_60",
    "lvl_250", "dd_60", "gap_national", "island_ret_5", "national_ret_5", "national_ret_20", "breadth_5",
    "days_to_idulfitri", "days_to_iduladha", "days_to_natal", "month",
    "unusable_last_20", "commodity", "province_id",
]
DROPPED = ["ret_1", "ret_5", "ret_10", "ret_20", "dist_ma20", "vol_20", "max_ret_5_60", "unusable_last_20"]
FEATURES = [f for f in ALL_FEATURES if f not in DROPPED]


def days_to_next(dates: pd.Series, events: list[str], cap: int = 120) -> pd.Series:
    ev = np.array(sorted(pd.to_datetime(events)), dtype="datetime64[ns]")
    d = dates.values.astype("datetime64[ns]")
    idx = np.searchsorted(ev, d)
    nxt = ev[np.minimum(idx, len(ev) - 1)]
    days = (nxt - d) / np.timedelta64(1, "D")
    days = np.where(idx >= len(ev), cap, days)
    return pd.Series(np.clip(days, 0, cap), index=dates.index)


def days_to_christmas(dates: pd.Series, cap: int = 120) -> pd.Series:
    this = pd.to_datetime(dates.dt.year.astype(str) + "-12-25")
    nxt = this.where(this >= dates, pd.to_datetime((dates.dt.year + 1).astype(str) + "-12-25"))
    return (nxt - dates).dt.days.clip(upper=cap)


def series_features(g: pd.DataFrame) -> pd.DataFrame:
    threshold = THRESHOLDS.get(str(g["commodity"].iloc[0]), DEFAULT_THRESHOLD)
    """g: one province and commodity, sorted by date. `obs` is the usable price, NaN otherwise."""
    g = g.copy()
    p = g["obs"].ffill(limit=10)  # carry a price across a short gap; never across a long one
    lp = np.log(p)
    for k in (1, 5, 10, 20):
        g[f"ret_{k}"] = lp - lp.shift(k)
    g["dist_ma20"] = lp - np.log(p.rolling(20, min_periods=10).mean())
    g["vol_20"] = (lp - lp.shift(1)).rolling(20, min_periods=10).std()
    g["max_ret_5_60"] = g["ret_5"].rolling(60, min_periods=20).max()  # biggest recent surge
    # where the price sits against its own past year: spikes tend to start from a trough
    g["lvl_250"] = lp - np.log(p.rolling(250, min_periods=120).median())
    g["dd_60"] = lp - np.log(p.rolling(60, min_periods=20).max())  # how far below the recent peak
    g["unusable_last_20"] = (~g["usable"]).astype(float).rolling(20, min_periods=1).sum()
    # label: the usable price HORIZON working days ahead against today's usable price
    future = g["obs"].shift(-HORIZON)
    change = future / g["obs"] - 1
    g["future_change"] = change
    g["label"] = np.where(change.notna(), (change >= threshold).astype(float), np.nan)
    g["p"] = p
    return g


def build(clean: pd.DataFrame) -> pd.DataFrame:
    df = clean[clean["commodity"].isin(COMMODITIES)].copy()
    df["obs"] = df["price"].where(df["usable"])
    df = df.sort_values(["province_id", "commodity", "date"])
    # an explicit loop: groupby.apply drops the grouping columns in recent pandas
    df = pd.concat([series_features(g) for _, g in df.groupby(["province_id", "commodity"], sort=True)], ignore_index=True)

    # cross-section features use only the same date, so they are known on day t
    nat = df.groupby(["commodity", "date"])["p"].transform("median")
    df["gap_national"] = np.log(df["p"] / nat)
    df["island"] = df["province_id"].map(ISLAND)
    df["island_ret_5"] = df.groupby(["island", "commodity", "date"])["ret_5"].transform("mean")
    df["national_ret_5"] = df.groupby(["commodity", "date"])["ret_5"].transform("median")
    df["national_ret_20"] = df.groupby(["commodity", "date"])["ret_20"].transform("median")
    # share of provinces where this commodity rose more than 5% over the last week
    df["breadth_5"] = df.groupby(["commodity", "date"])["ret_5"].transform(lambda r: (r > 0.05).mean())

    df["days_to_idulfitri"] = days_to_next(df["date"], IDULFITRI)
    df["days_to_iduladha"] = days_to_next(df["date"], IDULADHA)
    df["days_to_natal"] = days_to_christmas(df["date"])
    df["month"] = df["date"].dt.month
    df["commodity"] = df["commodity"].astype("category")
    keep = ["date", "province_id", "island", "commodity", "obs", "usable", "future_change", "label", *ALL_FEATURES]
    keep = list(dict.fromkeys(keep))
    return df[keep].reset_index(drop=True)


def main() -> None:
    out = build(pd.read_parquet(CLEAN))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(OUT, index=False)
    lab = out["label"].dropna()
    print(f"{len(out):,} baris, label tersedia {len(lab):,}, lonjakan {lab.mean():.1%}")
    print(out.groupby("commodity", observed=True)["label"].mean().mul(100).round(1).to_string())


if __name__ == "__main__":
    main()
