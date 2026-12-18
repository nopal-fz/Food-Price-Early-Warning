"""Contract for data/clean/prices.parquet. The daily flow refuses to write a table that breaks it."""

import pandera.pandas as pa

prices = pa.DataFrameSchema(
    {
        "date": pa.Column("datetime64[ns]"),
        "province_id": pa.Column(int, pa.Check.in_range(1, 34)),
        "commodity": pa.Column(str, pa.Check.str_length(min_value=3)),
        # PIHPS prices are rupiah per kg or per litre; anything outside this band is a parsing bug
        "price": pa.Column(float, pa.Check.in_range(1_000, 500_000), nullable=True),
        "frozen": pa.Column(bool),
        "outlier": pa.Column(bool),
        "usable": pa.Column(bool),
    },
    unique=["province_id", "commodity", "date"],
    strict=False,
    coerce=False,
)
