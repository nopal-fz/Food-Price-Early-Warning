import json
from datetime import date

import httpx

from fpew.ingest import backfill
from fpew.ingest.pihps import BASE, GridRequest, PihpsClient


def fake_client(tmp_path, calls):
    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url)
        if request.url.path.endswith("GetRefProvince"):
            return httpx.Response(200, json={"data": [{"id": 16, "name": "Jawa Timur"}, {"id": 13, "name": "DKI Jakarta"}]})
        if request.url.path.endswith("GetGridDataDaerah"):
            if len(calls) == 2:  # the first grid call fails once; the client must retry
                return httpx.Response(503)
            return httpx.Response(200, json={"data": []})
        return httpx.Response(404)

    http = httpx.Client(base_url=BASE, transport=httpx.MockTransport(handler))
    return PihpsClient(tmp_path, pause_seconds=0, client=http)


def test_grid_retries_then_stores_raw_with_request(tmp_path, monkeypatch):
    monkeypatch.setattr("tenacity.nap.time.sleep", lambda s: None)
    calls = []
    c = fake_client(tmp_path, calls)
    c.provinces()
    path = c.grid(GridRequest(16, date(2024, 1, 1), date(2024, 1, 31)))
    rec = json.loads(path.read_text())
    assert rec["request"]["province_id"] == "16" and rec["payload"] == {"data": []}
    assert sum("GetGridDataDaerah" in str(u) for u in calls) == 2


def test_history_skips_finished_years_already_on_disk(tmp_path, monkeypatch):
    monkeypatch.setattr("tenacity.nap.time.sleep", lambda s: None)
    calls = []
    c = fake_client(tmp_path, calls)
    calls.append("warmup")  # keep the one-time 503 away from these grid calls
    first = backfill.history(c, start_year=2024, today=date(2025, 3, 1))
    assert len(first) == 4  # 2 provinces x (2024, 2025)
    second = backfill.history(c, start_year=2024, today=date(2025, 3, 1))
    assert len(second) == 2  # 2024 is skipped; the current year refetches
