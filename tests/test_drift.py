import numpy as np
import pandas as pd

from fpew.monitor.drift import psi, report


def test_psi_is_small_for_the_same_distribution_and_large_for_a_shift():
    rng = np.random.default_rng(0)
    ref = pd.Series(rng.normal(0, 1, 5000))
    assert psi(ref, pd.Series(rng.normal(0, 1, 2000))) < 0.02
    assert psi(ref, pd.Series(rng.normal(1.5, 1, 2000))) > 0.25


def test_report_asks_for_retrain_when_many_features_drift():
    rng = np.random.default_rng(0)
    ref = pd.DataFrame({f"f{i}": rng.normal(0, 1, 3000) for i in range(4)})
    dates = pd.bdate_range("2025-01-01", periods=30)
    cur = pd.DataFrame({"date": np.repeat(dates, 50), **{f"f{i}": rng.normal(2, 1, 1500) for i in range(4)}})
    rep = report(cur, ref, {"trained_through": "2024-12-31"})
    assert rep["retrain"] and len(rep["drifted"]) == 4
