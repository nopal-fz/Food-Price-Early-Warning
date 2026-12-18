import numpy as np
import pandas as pd

from fpew.features.build import ALL_FEATURES as FEATURES, HORIZON, build, days_to_next


def panel(seed=0, n=120):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-01", periods=n)
    rows = []
    for prov in (12, 16, 2):
        for com in ("Cabai Rawit Merah", "Telur Ayam Ras Segar"):
            price = 40000 * np.exp(np.cumsum(rng.normal(0, 0.02, n)))
            rows.append(pd.DataFrame({"date": dates, "province_id": prov, "commodity": com, "price": price.round(-1)}))
    df = pd.concat(rows, ignore_index=True)
    df["usable"] = True
    return df


def test_features_do_not_use_the_future():
    base = panel()
    cut = pd.Timestamp(base["date"].sort_values().unique()[80])
    changed = base.copy()
    later = changed["date"] > cut
    changed.loc[later, "price"] *= 3  # rewrite the future
    a = build(base).set_index(["province_id", "commodity", "date"]).sort_index()
    b = build(changed).set_index(["province_id", "commodity", "date"]).sort_index()
    past = a.index.get_level_values("date") <= cut
    feats = [f for f in FEATURES if f not in ("commodity", "province_id")]
    pd.testing.assert_frame_equal(a.loc[past, feats], b.loc[past, feats])
    # labels near the cut DO change, because they look ahead by design
    assert not a.loc[past, "label"].equals(b.loc[past, "label"])


def test_label_is_the_ten_day_ahead_rise():
    df = panel()
    df = df[(df.province_id == 16) & (df.commodity == "Cabai Rawit Merah")].reset_index(drop=True)
    df.loc[30 + HORIZON, "price"] = df.loc[30, "price"] * 1.5  # above the 45% chili threshold
    df.loc[40 + HORIZON, "price"] = df.loc[40, "price"] * 1.2  # a 20% chili rise is routine, not a spike
    out = build(df)
    assert out.loc[30, "label"] == 1.0
    assert out.loc[40, "label"] == 0.0
    assert out["label"].tail(HORIZON).isna().all()


def test_unusable_days_are_not_labels_or_feature_inputs():
    df = panel()
    df.loc[df.index[5], "usable"] = False
    df.loc[df.index[5], "price"] = 10 * df.loc[df.index[5], "price"]  # an outlier that must not leak in
    out = build(df)
    s = out[(out.province_id == df.loc[df.index[5], "province_id"]) & (out.commodity == df.loc[df.index[5], "commodity"])]
    assert s["ret_1"].abs().max() < 0.2
    assert np.isnan(s.iloc[5]["label"])


def test_days_to_next_event():
    d = pd.Series(pd.to_datetime(["2024-04-01", "2024-04-10", "2024-04-11"]))
    assert list(days_to_next(d, ["2024-04-10", "2025-03-31"])) == [9, 0, 120]
