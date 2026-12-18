import numpy as np
import pandas as pd

from fpew.features.build import HORIZON
from fpew.train.evaluate import folds, recall_at_alerts


def test_folds_embargo_the_days_whose_labels_reach_into_the_test_year():
    dates = pd.bdate_range("2019-01-01", "2022-12-31")
    df = pd.DataFrame({"date": dates, "label": np.r_[1.0, np.zeros(len(dates) - 1)]})
    for f in folds(df, first_test_year=2021):
        start = pd.Timestamp(f"{f.year}-01-01")
        gap = len(pd.bdate_range(f.train["date"].max(), start)) - 1
        assert gap >= HORIZON
        assert f.test["date"].dt.year.eq(f.year).all()


def test_recall_at_alerts():
    y = np.array([1, 0, 1, 0, 0, 0])
    s = np.array([0.9, 0.8, 0.1, 0.2, 0.3, 0.0])
    rec, prec = recall_at_alerts(y, s, alerts_per_day=1, n_days=2)
    assert (rec, prec) == (0.5, 0.5)
