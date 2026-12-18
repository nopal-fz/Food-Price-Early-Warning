"""Daily and weekly flows.

    uv run python flows/daily.py            # one daily run now
    uv run python flows/daily.py --serve    # register schedules and keep running (Docker uses this)

Daily, after the 14:00 WIB PIHPS update: re-fetch the last 14 days (late corrections land here),
rebuild clean data and features, score, and check drift. Weekly on Sunday: retrain if the drift report
asks for it, or if the model is older than 120 days. A run that breaks the Pandera contract stops
before anything is overwritten.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
from prefect import flow, get_run_logger, task

from fpew.clean import build as clean
from fpew.features import build as features
from fpew.ingest.backfill import RAW, recent
from fpew.ingest.pihps import PihpsClient
from fpew.monitor import drift
from fpew.serve import predict
from fpew.train import fit


@task(retries=2, retry_delay_seconds=600)
def ingest(days: int = 14) -> None:
    recent(PihpsClient(RAW, pause_seconds=3.0), days=days)


@task
def rebuild() -> int:
    df = clean.build()  # raises on a broken contract, so nothing below runs
    clean.OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(clean.OUT, index=False)
    feats = features.build(df)
    features.OUT.parent.mkdir(parents=True, exist_ok=True)
    feats.to_parquet(features.OUT, index=False)
    return len(feats)


@task
def score() -> int:
    booster, meta = predict.load_model()
    out = predict.score(pd.read_parquet(features.OUT), booster, meta)
    predict.OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(predict.OUT, index=False)
    return int(out["alert"].sum())


@task
def check_drift() -> dict:
    return drift.main()


@task
def retrain() -> dict:
    return fit.fit(pd.read_parquet(features.OUT))


@flow(name="fpew-daily")
def daily(days: int = 14) -> None:
    log = get_run_logger()
    ingest(days)
    n = rebuild()
    if not (fit.MODEL_DIR / "lgbm.txt").exists():
        log.info("belum ada model, latih dulu")
        retrain()
    alerts = score()
    rep = check_drift()
    log.info(f"{n} baris fitur, {alerts} peringatan, retrain={rep['retrain']}")


@flow(name="fpew-weekly-retrain")
def weekly() -> None:
    log = get_run_logger()
    report = json.loads(Path(drift.REPORT).read_text()) if Path(drift.REPORT).exists() else {"retrain": True}
    if report["retrain"]:
        meta = retrain()
        score()
        log.info(f"model baru, validasi {meta['validation']}")
    else:
        log.info("tidak perlu retrain minggu ini")


if __name__ == "__main__":
    if "--serve" in sys.argv:
        from prefect import serve

        serve(
            daily.to_deployment("daily", cron="30 15 * * 1-5", timezone="Asia/Jakarta"),
            weekly.to_deployment("weekly", cron="0 6 * * 0", timezone="Asia/Jakarta"),
        )
    else:
        daily()
