"""Turn a raw PIHPS grid into long rows: one commodity, one province, one date, one price."""

from __future__ import annotations

import re
from datetime import datetime

import pandas as pd

DATE_KEY = re.compile(r"^\d{2}/\d{2}/\d{4}$")


def parse_price(value: object) -> float | None:
    """PIHPS prints prices like "39,250" (comma = thousands). Empty cells come as "-", "" or null."""
    if value is None:
        return None
    text = str(value).strip()
    if text in {"", "-", "0"}:
        return None
    digits = text.replace(",", "").replace(".", "")
    return float(digits) if digits.isdigit() else None


def grid_to_long(record: dict, province_id: int | None) -> pd.DataFrame:
    """Keep the commodity rows (level 2); level-1 rows are category averages the site computes."""
    rows = []
    for item in record["payload"]["data"]:
        if item.get("level") != 2:
            continue
        name = str(item["name"]).strip()  # "Cabai Merah Keriting " has a trailing space at the source
        for key, value in item.items():
            if DATE_KEY.match(key):
                rows.append(
                    {
                        "date": datetime.strptime(key, "%d/%m/%Y").date(),
                        "province_id": province_id,
                        "commodity": name,
                        "price": parse_price(value),
                        "fetched_at": record["fetched_at"],
                    }
                )
    df = pd.DataFrame(rows, columns=["date", "province_id", "commodity", "price", "fetched_at"])
    return df.sort_values(["commodity", "date"]).reset_index(drop=True)


def frozen_days(df: pd.DataFrame, min_run: int = 3) -> pd.DataFrame:
    """Find dates on which no commodity in a province changed price, in runs of `min_run` or more.

    Around Idulfitri the site carries the last survey value forward: in Jawa Timur every commodity
    stays identical from 8 to 15 April 2024, then jumps (shallots 39,250 to 54,200). One flat series
    is normal (cooking oil often holds a price for weeks); all of them flat at once is a pause in
    the survey. Those days are not observations, so features must not read them as "no change".
    Returns one row per (province_id, date) with a boolean `frozen`.
    """
    wide = df.pivot_table(index=["province_id", "date"], columns="commodity", values="price", dropna=False)
    out = []
    for prov, g in wide.groupby(level="province_id", dropna=False):
        g = g.sort_index()
        unchanged = (g.diff().abs().fillna(1).sum(axis=1) == 0) & g.notna().any(axis=1)
        run_id = (~unchanged).cumsum()
        run_len = unchanged.groupby(run_id).transform("sum")
        flagged = unchanged & (run_len >= min_run)
        # the first day of a frozen run is a real observation; the repeats after it are not
        out.append(pd.DataFrame({"province_id": prov, "date": g.index.get_level_values("date"), "frozen": flagged.values}))
    return pd.concat(out, ignore_index=True)
