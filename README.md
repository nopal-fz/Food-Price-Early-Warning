# Food Price Early Warning

Flags which Indonesian provinces are likely to see an unusual jump in a staple food price within the next two weeks, using daily market prices that Bank Indonesia publishes on [PIHPS Nasional](https://www.bi.go.id/hargapangan).

**Live demo:** https://food-price-early-warning.streamlit.app/ (dashboard on a snapshot of the data up to 18 Dec 2026).

The whole path is here: scraping a government site, cleaning data with holiday gaps and frozen survey days, building leak-free features, rolling-origin evaluation against baselines, and a small production setup that refreshes itself every working day.

## The problem

Regional inflation teams (TPID) and traders watch food prices province by province. A chili price that doubles in two weeks is common; a 5% jump in rice is news. The useful question is not "what will the price be" but "which of the ~270 province-commodity pairs should someone look at today".

So the target is a classification:

> For province *p*, commodity *c*, day *t*: does the price rise by at least *θ<sub>c</sub>* within the next 10 working days?

*θ<sub>c</sub>* is per commodity: the 95th percentile of 10-day changes over 2018–2020 (years no test fold uses), rounded to 5 points, with a 5% floor.

| Commodity | Spike threshold |
|---|---|
| Cabai rawit merah | 45% |
| Cabai merah keriting | 35% |
| Bawang merah, bawang putih | 20% |
| Daging ayam ras | 15% |
| Telur ayam ras | 10% |
| Beras medium I, minyak goreng curah | 5% |

A flat 10% threshold was the first version. Chili then "spiked" on 28% of days and rice on 0.1%, so the alert list was all chili noise and never rice.

## Data

- Source: PIHPS JSON endpoints behind the public table page (`GetGridDataDaerah`). One request returns one province, all 21 commodities, one year.
- Backfill: 34 provinces × 2018–2026 = 306 requests, a 3-second pause between them, about 65 minutes. 57 MB of raw JSON, 1.6 million price rows.
- Raw responses are stored as fetched (with request and fetch time). Cleaning reads only from disk, so it can be rerun without hitting BI again.
- `robots.txt` on bi.go.id allows the path. The client sends an identifying User-Agent and retries with exponential backoff.

What makes it messy, all documented in [`notebooks/01_data_quality.ipynb`](notebooks/01_data_quality.ipynb):

- **Holidays.** Up to 2021, holidays are empty cells. From 2022 BI fills them with the previous price, so a Lebaran week looks like eight days of perfectly flat prices followed by a jump. A run of 3+ days where every commodity in a province is unchanged is flagged `frozen`.
- **Typos and one-day jumps.** Flagged when a price sits more than 6 robust standard deviations from the centred 11-day median (2,746 points). A real, lasting rise moves the median with it and is not flagged.
- **Gaps.** 3–7% of cells are empty depending on commodity, and some province-years are much worse (Papua Barat 2021: 12%).
- **Revisions.** The most recent days get corrected later, so the daily job always re-fetches the last 14 days and the newest fetch wins.

Flagged rows are kept in the table with `usable = False`. Features and labels only use usable prices.

## Features

All features for day *t* use data published up to *t*. `tests/test_features.py` rewrites the future of a synthetic panel and asserts that past features do not change.

| Group | Features |
|---|---|
| Price level | log price vs its 250-day median, drawdown from the 60-day high |
| Cross-section | gap to the national median, 5-day change on the same island, national 5- and 20-day change, share of provinces up more than 5% this week |
| Calendar | days to Idulfitri, Iduladha and Christmas, month |
| Identity | commodity, province |

Own-series momentum (1–20 day returns, volatility, distance to the 20-day mean) is computed but not fed to the model. Group ablation ([`scripts/ablation.py`](scripts/ablation.py)), mean PR-AUC:

| Variant | 2021–2023 | 2024–2026 |
|---|---|---|
| All features | 0.113 | 0.169 |
| Without cross-section | 0.082 | 0.122 |
| Without identity | 0.086 | 0.148 |
| Without calendar | 0.114 | 0.143 |
| Without momentum + data quality (**chosen**) | 0.114 | 0.186 |

Removing momentum was neutral on the early folds and better on the late ones. The late-fold gain is partly a product of looking at those folds, so the honest reading is "momentum adds nothing", not "removing it adds 0.017".

## Evaluation

Rolling origin: train on every year before *Y*, test on *Y*, with a 10-working-day embargo so no training label looks into the test year. Base rate is 2–4% positives.

| Model | PR-AUC (mean 2021–2026) | Recall at 20 alerts/day | Precision at 20 alerts/day |
|---|---|---|---|
| Momentum (5-day rise as score, no learning) | 0.065 | 0.23 | 0.09 |
| Seasonal (historical spike rate per commodity, province, month) | 0.052 | 0.15 | 0.06 |
| Logistic regression | 0.113 | 0.34 | 0.13 |
| **LightGBM** | **0.150** | **0.37** | **0.15** |

On 2026 alone, LightGBM reaches PR-AUC 0.197 against a 2.3% base rate.

The production threshold is set as a reading budget: about 10 alerts per working day across Indonesia. On the 2026 validation year that gives **20% precision and 34% recall**, so one in five alerts is a real spike and a third of spikes are caught 10 working days ahead. That is useful as a triage list and not good enough to act on without a human look. Precision this low is expected for a 2–4% event driven by weather and supply shocks the model never sees.

## Production

```
PIHPS (bi.go.id)
   │  Prefect, weekdays 15:30 WIB: re-fetch last 14 days
   ▼
data/raw/<fetch date>/*.json ──► clean (Pandera contract) ──► features ──► score ──► drift check
                                                                              │            │
                                                     models/ (LightGBM + MLflow)   reports/drift.json
                                                                              │
                                                    FastAPI /alerts, /risk/{province}   Streamlit dashboard
```

- **Prefect** runs the daily flow and a weekly retrain flow (Sunday). Retraining happens when 3+ features drift (PSI > 0.25 over the last 20 working days against the last training year) or the model is older than 120 days. Calendar features are excluded from drift because they move by construction.
- **Pandera** guards the clean table. A run that breaks the contract stops before anything is overwritten.
- **MLflow** logs every fit (params, validation metrics, threshold, model files) to `sqlite:///mlflow.db`.
- **FastAPI**: `/health`, `/alerts?province_id=&commodity=&min_risk=`, `/risk/{province_id}`. On a 2-core sandbox with one worker: 265 req/s at 50 concurrent clients, p95 325 ms ([`scripts/load_test.py`](scripts/load_test.py)).
- **Streamlit**: risk heatmap by province and commodity, today's alerts, and price history with frozen and outlier days marked.

## Run it

Needs [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run python -m fpew.ingest.backfill history --start-year 2018   # ~65 min, resumable
uv run python -m fpew.clean.build
uv run python -m fpew.features.build
uv run python -m fpew.train.evaluate        # rolling-origin table above
uv run python -m fpew.train.fit             # production model + threshold
uv run python -m fpew.serve.predict
uv run uvicorn fpew.serve.api:app           # http://localhost:8000/docs
uv run streamlit run dashboard/app.py       # http://localhost:8501
uv run pytest -q
```

Or with Docker Compose (worker with Prefect schedules, API, dashboard, sharing `./data`, `./models`, `./reports`):

```bash
docker compose run --rm worker python -m fpew.ingest.backfill history --start-year 2018
docker compose run --rm worker python flows/daily.py
docker compose up -d
```

## Layout

```
src/fpew/
  ingest/    PIHPS client, backfill, province ids
  clean/     parsing, frozen-day and outlier flags, Pandera schema
  features/  features, labels, spike thresholds
  train/     rolling-origin evaluation, production fit
  serve/     scoring, FastAPI
  monitor/   PSI drift and retrain decision
flows/       Prefect daily and weekly flows
dashboard/   Streamlit app
notebooks/   data quality
scripts/     ablation, load test, notebook builder
```

## Limits

- Traditional-market prices only (PIHPS price type 1). Modern retail and wholesale are available from the same endpoint and are not used yet.
- No weather, harvest calendar or shipping data. Most chili and shallot spikes start with rain, and the model only sees them once neighbouring provinces react.
- Eight commodities are modelled. The other 13 are cleaned and stored.
- The Docker image was not built in the development sandbox (no registry access there). The frozen lockfile was installed and imported from scratch instead.
