import json

import numpy as np
import pandas as pd

from fpew.clean.build import build, flag_outliers


def write_raw(tmp_path, fetched_at, prov, values_by_date):
    data = [{"no": 1, "name": "Cabai Rawit Merah", "level": 2, **values_by_date},
            {"no": 2, "name": "Gula Pasir Lokal", "level": 2, **{d: "17,000" for d in values_by_date}}]
    folder = tmp_path / fetched_at[:10]
    folder.mkdir(parents=True, exist_ok=True)
    rec = {"request": {"province_id": str(prov)}, "fetched_at": fetched_at, "payload": {"data": data}}
    (folder / f"grid_prov{prov:02d}_all_x.json").write_text(json.dumps(rec))


def test_newest_fetch_wins_and_flags_are_added(tmp_path):
    days = [f"{d:02d}/01/2025" for d in (6, 7, 8, 9, 10, 13, 14)]
    write_raw(tmp_path, "2025-01-14T10:00:00", 16, {d: "50,000" for d in days})
    write_raw(tmp_path, "2025-01-15T10:00:00", 16, {days[-1]: "52,000"})
    df = build(tmp_path)
    row = df[(df.commodity == "Cabai Rawit Merah") & (df.date == "2025-01-14")].iloc[0]
    assert row.price == 52000
    assert {"frozen", "outlier", "usable"} <= set(df.columns)


def test_outlier_catches_a_tenfold_typo_but_not_a_real_step():
    dates = pd.date_range("2025-01-01", periods=40, freq="B")
    price = np.r_[np.full(20, 40000.0), np.full(20, 52000.0)]  # a real 30% step
    price[10] = 400000  # a typo
    df = pd.DataFrame({"province_id": 16, "commodity": "Cabai", "date": dates, "price": price})
    flags = flag_outliers(df)
    assert flags.iloc[10] and flags.sum() == 1
