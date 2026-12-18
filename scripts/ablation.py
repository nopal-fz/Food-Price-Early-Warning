"""Feature-group ablation: drop one group, retrain, compare mean PR-AUC on 2021-2023 and on 2024-2026.

    uv run python scripts/ablation.py
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from fpew.features.build import ALL_FEATURES as FEATURES
from fpew.train.evaluate import folds, lightgbm

GROUPS = {
    "momentum": ["ret_1", "ret_5", "ret_10", "ret_20", "dist_ma20", "vol_20", "max_ret_5_60"],
    "level": ["lvl_250", "dd_60"],
    "cross_section": ["gap_national", "island_ret_5", "national_ret_5", "national_ret_20", "breadth_5"],
    "calendar": ["days_to_idulfitri", "days_to_iduladha", "days_to_natal", "month"],
    "data_quality": ["unusable_last_20"],
    "identity": ["commodity", "province_id"],
}

df = pd.read_parquet("data/features/features.parquet")
fs = folds(df)
variants = [("all features", []), *[(f"without {g}", cols) for g, cols in GROUPS.items()],
            ("without momentum and data_quality (chosen)", GROUPS["momentum"] + GROUPS["data_quality"])]
rows = []
for name, drop in variants:
    feats = [f for f in FEATURES if f not in drop]
    scores = {f.year: average_precision_score(f.test["label"], lightgbm(f.train, f.test, features=feats)) for f in fs}
    rows.append({"variant": name,
                 "pr_auc_2021_2023": round(float(np.mean([v for y, v in scores.items() if y <= 2023])), 4),
                 "pr_auc_2024_2026": round(float(np.mean([v for y, v in scores.items() if y >= 2024])), 4)})
    print(rows[-1])
Path("reports").mkdir(exist_ok=True)
Path("reports/ablation.json").write_text(json.dumps(rows, indent=2))
