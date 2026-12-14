import json
from datetime import date
from pathlib import Path

from fpew.clean.parse import frozen_days, grid_to_long, parse_price
from fpew.ingest.pihps import GridRequest

FIX = Path(__file__).parent / "fixtures" / "grid_jatim_lebaran2024.json"


def test_parse_price_handles_thousands_and_blanks():
    assert parse_price("39,250") == 39250
    assert parse_price("155,000") == 155000
    assert parse_price("-") is None and parse_price("") is None and parse_price(None) is None


def test_grid_to_long_keeps_commodity_rows_and_strips_names():
    df = grid_to_long(json.loads(FIX.read_text()), province_id=16)
    assert set(df.commodity) == {"Bawang Merah Ukuran Sedang", "Cabai Merah Keriting", "Minyak Goreng Curah"}
    assert len(df) == 3 * 11
    row = df[(df.commodity == "Bawang Merah Ukuran Sedang") & (df.date == date(2024, 4, 16))].iloc[0]
    assert row.price == 54200
    assert df[(df.commodity == "Minyak Goreng Curah") & (df.date == date(2024, 4, 17))].price.isna().all()


def test_frozen_days_catches_the_lebaran_pause_not_a_flat_series():
    df = grid_to_long(json.loads(FIX.read_text()), province_id=16)
    f = frozen_days(df).set_index("date")["frozen"]
    # 5 April is the last survey; 8 to 15 April repeat it for every commodity
    assert not f[date(2024, 4, 5)]
    assert all(f[date(2024, 4, d)] for d in (8, 9, 10, 11, 12, 15))
    assert not f[date(2024, 4, 16)] and not f[date(2024, 4, 4)]
    # cooking oil alone stays flat from 3 April, which is not a pause
    assert not f[date(2024, 4, 4)]


def test_grid_request_params_and_name():
    r = GridRequest(province_id=16, start=date(2024, 1, 1), end=date(2024, 12, 31))
    assert r.params()["province_id"] == "16" and r.params()["comcat_id"] == ""
    assert r.raw_name() == "grid_prov16_all_20240101_20241231.json"
    assert GridRequest(None, date(2024, 1, 1), date(2024, 1, 31), "com_14").raw_name().startswith("grid_national_com_14")
