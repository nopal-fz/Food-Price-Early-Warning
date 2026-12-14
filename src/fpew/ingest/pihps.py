"""Client for the public JSON endpoints behind PIHPS Nasional (bi.go.id/hargapangan).

The table pages on the site load their data from these endpoints. robots.txt on www.bi.go.id
allows /hargapangan. The client is deliberately slow: one connection, a pause between requests,
retries with backoff, and every raw response is written to disk before it is parsed, so the
data can be reprocessed without asking the site again.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path

import httpx
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

BASE = "https://www.bi.go.id/hargapangan/WebSite/TabelHarga/"
USER_AGENT = "fpew/0.1 (portfolio project; github.com/nopal-fz/Food-Price-Early-Warning)"
TRADITIONAL_MARKET = 1  # price_type_id for "Pasar Tradisional"
DAILY = 1  # tipe_laporan for the daily report


@dataclass(frozen=True)
class GridRequest:
    province_id: int | None  # None = national average
    start: date
    end: date
    commodity_id: str = ""  # "" = every commodity, "com_14" = one commodity
    price_type_id: int = TRADITIONAL_MARKET

    def params(self) -> dict[str, str]:
        return {
            "price_type_id": str(self.price_type_id),
            "comcat_id": self.commodity_id,
            "province_id": "" if self.province_id is None else str(self.province_id),
            "regency_id": "",
            "market_id": "",
            "tipe_laporan": str(DAILY),
            "start_date": self.start.isoformat(),
            "end_date": self.end.isoformat(),
        }

    def raw_name(self) -> str:
        prov = "national" if self.province_id is None else f"prov{self.province_id:02d}"
        com = self.commodity_id or "all"
        return f"grid_{prov}_{com}_{self.start:%Y%m%d}_{self.end:%Y%m%d}.json"


class PihpsClient:
    def __init__(self, raw_dir: Path, pause_seconds: float = 3.0, client: httpx.Client | None = None):
        self.raw_dir = raw_dir
        self.pause = pause_seconds
        self.http = client or httpx.Client(base_url=BASE, headers={"User-Agent": USER_AGENT}, timeout=60)
        self._last = 0.0

    def _wait(self) -> None:
        delta = time.monotonic() - self._last
        if delta < self.pause:
            time.sleep(self.pause - delta)
        self._last = time.monotonic()

    @retry(
        retry=retry_if_exception_type((httpx.TransportError, httpx.HTTPStatusError)),
        wait=wait_exponential(multiplier=5, max=120),
        stop=stop_after_attempt(5),
        reraise=True,
    )
    def _get(self, path: str, params: dict[str, str] | None = None) -> dict:
        self._wait()
        r = self.http.get(path, params=params)
        r.raise_for_status()
        return r.json()

    def provinces(self) -> list[dict]:
        return self._get("GetRefProvince")["data"]

    def commodities(self) -> list[dict]:
        return self._get("GetRefCommodityAndCategory")["data"]

    def grid(self, req: GridRequest, fetched_at: datetime | None = None) -> Path:
        """Fetch one grid, store it raw with the time it was fetched, and return the file path."""
        payload = self._get("GetGridDataDaerah", req.params())
        fetched_at = fetched_at or datetime.now(timezone.utc)
        folder = self.raw_dir / fetched_at.strftime("%Y-%m-%d")
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / req.raw_name()
        record = {"request": req.params(), "fetched_at": fetched_at.isoformat(), "payload": payload}
        path.write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
        return path
