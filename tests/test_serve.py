import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from fpew.features.build import build
from fpew.train.fit import fit, pick_threshold


@pytest.fixture()
def trained(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path}/mlflow.db")
    rng = np.random.default_rng(1)
    dates = pd.bdate_range("2019-01-01", "2022-06-30")
    rows = []
    for prov in (12, 13, 16):
        for com in ("Cabai Rawit Merah", "Telur Ayam Ras Segar"):
            price = 40000 * np.exp(np.cumsum(rng.normal(0, 0.03, len(dates))))
            rows.append(pd.DataFrame({"date": dates, "province_id": prov, "commodity": com, "price": price}))
    clean = pd.concat(rows, ignore_index=True).assign(usable=True)
    feats = build(clean)
    meta = fit(feats, model_dir=tmp_path / "models")
    return tmp_path, feats, meta


def test_fit_writes_model_and_threshold(trained):
    root, feats, meta = trained
    assert (root / "models" / "lgbm.txt").exists()
    assert 0 < meta["threshold"] < 1
    assert meta["trained_through"] <= str(feats["date"].max().date())


def test_api_serves_latest_predictions(trained, monkeypatch):
    root, feats, meta = trained
    from fpew.serve.predict import load_model, score

    booster, meta = load_model(root / "models")
    pred = score(feats, booster, meta)
    (root / "data" / "predictions").mkdir(parents=True)
    pred.to_parquet(root / "data" / "predictions" / "latest.parquet")

    import fpew.serve.api as api
    monkeypatch.setattr(api, "PRED", root / "data" / "predictions" / "latest.parquet")
    monkeypatch.setattr(api, "META", root / "models" / "meta.json")
    client = TestClient(api.app)
    h = client.get("/health").json()
    assert h["status"] == "ok" and h["predictions_for"] == str(feats["date"].max().date())
    all_rows = client.get("/alerts", params={"min_risk": 0}).json()
    assert len(all_rows) == 6 and all_rows[0]["risk"] >= all_rows[-1]["risk"]
    assert all_rows[0]["province"] in {"Jawa Barat", "DKI Jakarta", "Jawa Timur"}
    assert client.get("/risk/16").status_code == 200
    assert client.get("/risk/99").status_code == 404


def test_pick_threshold_matches_the_alert_budget():
    y = np.array([0, 0, 1, 0, 1, 1])
    s = np.array([0.1, 0.2, 0.3, 0.4, 0.8, 0.9])
    thr, prec, rec = pick_threshold(y, s, n_days=3, per_day=1)  # budget: 3 alerts
    assert thr == 0.4 and prec == 2 / 3 and rec == 2 / 3
