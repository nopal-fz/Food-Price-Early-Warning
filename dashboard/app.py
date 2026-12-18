"""Streamlit dashboard: today's alerts, and the price history behind any one of them.

    uv run streamlit run dashboard/app.py
"""

import json
import os
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from fpew.ingest.provinces import PROVINCES

PRED = Path(os.environ.get("FPEW_PREDICTIONS", "data/predictions/latest.parquet"))
CLEAN = Path(os.environ.get("FPEW_CLEAN", "data/clean/prices.parquet"))
META = Path(os.environ.get("FPEW_MODEL_META", "models/meta.json"))
DRIFT = Path(os.environ.get("FPEW_DRIFT", "reports/drift.json"))

st.set_page_config(page_title="Early warning harga pangan", layout="wide")


@st.cache_data(ttl=600)
def load(path: str, mtime: float) -> pd.DataFrame:
    df = pd.read_parquet(path)
    if "province_id" in df:
        df["provinsi"] = df["province_id"].map(PROVINCES)
    return df


if not PRED.exists():
    st.warning("Belum ada prediksi. Jalankan `uv run python flows/daily.py` dulu.")
    st.stop()

pred = load(str(PRED), PRED.stat().st_mtime)
meta = json.loads(META.read_text())
day = pred["date"].max()

st.title("Early warning lonjakan harga pangan")
st.caption(
    f"Data PIHPS Bank Indonesia sampai {day:%d %b %Y}. Lonjakan = kenaikan dalam 10 hari kerja yang tergolong tidak "
    f"biasa untuk komoditas itu (cabai rawit 45%, beras 5%; lihat kolom ambang). Peringatan muncul kalau peluangnya "
    f"di atas {meta['threshold']:.2f} (presisi validasi {meta['validation']['precision_at_threshold']:.0%}, "
    f"recall {meta['validation']['recall_at_threshold']:.0%} di tahun {meta['validation']['year']})."
)

c1, c2, c3 = st.columns(3)
c1.metric("Peringatan hari ini", int(pred["alert"].sum()))
c2.metric("Provinsi terdampak", pred.loc[pred["alert"], "province_id"].nunique())
if DRIFT.exists():
    d = json.loads(DRIFT.read_text())
    c3.metric("Status model", "perlu retrain" if d["retrain"] else "stabil", help="; ".join(d["reasons"]) or None)

coms = sorted(pred["commodity"].astype(str).unique())
pick = st.multiselect("Komoditas", coms, default=coms)
view = pred[pred["commodity"].astype(str).isin(pick)]

st.subheader("Risiko per provinsi dan komoditas")
heat = view.pivot_table(index="provinsi", columns="commodity", values="risk", observed=True)
heat = heat.loc[heat.max(axis=1).sort_values(ascending=False).index]
fig = go.Figure(go.Heatmap(z=heat.values, x=heat.columns.astype(str), y=heat.index, colorscale="Reds", zmin=0, zmax=1,
                           hovertemplate="%{y}<br>%{x}<br>risiko %{z:.2f}<extra></extra>"))
fig.update_layout(height=max(400, 22 * len(heat)), margin=dict(l=0, r=0, t=10, b=0))
st.plotly_chart(fig, width='stretch')

st.subheader("Daftar peringatan")
alerts = view[view["alert"]][["provinsi", "commodity", "obs", "spike_threshold", "ret_5", "ret_20", "gap_national", "risk"]]
st.dataframe(
    alerts.rename(columns={"commodity": "komoditas", "obs": "harga (Rp)", "spike_threshold": "ambang lonjakan", "ret_5": "naik 5 hari", "ret_20": "naik 20 hari",
                           "gap_national": "selisih vs nasional", "risk": "risiko"}),
    hide_index=True, width='stretch',
)

st.subheader("Riwayat harga")
a, b = st.columns(2)
prov = a.selectbox("Provinsi", sorted(PROVINCES.values()), index=sorted(PROVINCES.values()).index("Jawa Timur"))
com = b.selectbox("Komoditas ", coms)
clean = load(str(CLEAN), CLEAN.stat().st_mtime)
s = clean[(clean["provinsi"] == prov) & (clean["commodity"] == com)].sort_values("date")
s = s[s["date"] >= day - pd.Timedelta(days=730)]
fig2 = go.Figure()
fig2.add_scatter(x=s["date"], y=s["price"].where(s["usable"]), mode="lines", name="harga", line=dict(width=2))
bad = s[~s["usable"] & s["price"].notna()]
fig2.add_scatter(x=bad["date"], y=bad["price"], mode="markers", name="ditandai (beku/outlier)", marker=dict(size=8, symbol="x"))
fig2.update_layout(height=380, margin=dict(l=0, r=0, t=10, b=0), yaxis_title="Rp", hovermode="x unified")
st.plotly_chart(fig2, width='stretch')
