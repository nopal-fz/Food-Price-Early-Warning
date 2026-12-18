"""Read-only API over the latest predictions.

    uv run uvicorn fpew.serve.api:app --reload
"""

from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException, Query

from fpew.ingest.provinces import PROVINCES

PRED = Path(os.environ.get("FPEW_PREDICTIONS", "data/predictions/latest.parquet"))
META = Path(os.environ.get("FPEW_MODEL_META", "models/meta.json"))

app = FastAPI(title="Food Price Early Warning", version="0.1.0")


@lru_cache(maxsize=1)
def _load(mtime: float) -> pd.DataFrame:
    df = pd.read_parquet(PRED)
    df["province"] = df["province_id"].map(PROVINCES)
    return df


def predictions() -> pd.DataFrame:
    if not PRED.exists():
        raise HTTPException(503, "belum ada prediksi; jalankan flow harian dulu")
    return _load(PRED.stat().st_mtime)  # cache is keyed on file time, so a new run is picked up


def records(df: pd.DataFrame) -> list[dict]:
    out = df.assign(date=df["date"].dt.strftime("%Y-%m-%d"), commodity=df["commodity"].astype(str))
    return json.loads(out.to_json(orient="records"))


@app.get("/health")
def health() -> dict:
    meta = json.loads(META.read_text()) if META.exists() else {}
    df = predictions() if PRED.exists() else None
    return {
        "status": "ok" if df is not None else "no_predictions",
        "predictions_for": None if df is None else str(df["date"].max().date()),
        "model_trained_through": meta.get("trained_through"),
        "threshold": meta.get("threshold"),
    }


@app.get("/alerts")
def alerts(province_id: int | None = None, commodity: str | None = None,
           min_risk: float | None = Query(None, ge=0, le=1), limit: int = Query(50, ge=1, le=500)) -> list[dict]:
    df = predictions()
    df = df[df["risk"] >= min_risk] if min_risk is not None else df[df["alert"]]
    if province_id is not None:
        df = df[df["province_id"] == province_id]
    if commodity is not None:
        df = df[df["commodity"].astype(str).str.lower() == commodity.lower()]
    return records(df.head(limit))


@app.get("/risk/{province_id}")
def risk(province_id: int) -> list[dict]:
    df = predictions()
    df = df[df["province_id"] == province_id]
    if df.empty:
        raise HTTPException(404, f"provinsi {province_id} tidak ada di prediksi terakhir")
    return records(df)
