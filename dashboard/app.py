"""Streamlit dashboard, written for people who are not data scientists.

    uv run streamlit run dashboard/app.py

Three questions, in this order: what is happening today, where (map per commodity), and what it means for my
province. Model details sit in an expander at the bottom.
"""

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))  # works without installing the package (Streamlit Community Cloud)

from fpew.ingest.provinces import PROVINCES  # noqa: E402


def pick(env: str, local: str, demo: str) -> Path:
    """Env var first, then the pipeline's own output, then the committed snapshot in demo/."""
    if os.environ.get(env):
        return Path(os.environ[env])
    return ROOT / local if (ROOT / local).exists() else ROOT / "demo" / demo


PRED = pick("FPEW_PREDICTIONS", "data/predictions/latest.parquet", "latest.parquet")
CLEAN = pick("FPEW_CLEAN", "data/clean/prices.parquet", "prices.parquet")
META = pick("FPEW_MODEL_META", "models/meta.json", "meta.json")
DRIFT = pick("FPEW_DRIFT", "reports/drift.json", "drift.json")
GEO = ROOT / "dashboard" / "indonesia-provinces.geojson"
DEMO = PRED.parent.name == "demo"

# Short names people use at the market. PIHPS reports every one of these per kg.
NAMES = {
    "Cabai Rawit Merah": "Cabai rawit merah",
    "Cabai Merah Keriting": "Cabai merah keriting",
    "Bawang Merah Ukuran Sedang": "Bawang merah",
    "Bawang Putih Ukuran Sedang": "Bawang putih",
    "Beras Kualitas Medium I": "Beras medium",
    "Daging Ayam Ras Segar": "Daging ayam ras",
    "Telur Ayam Ras Segar": "Telur ayam ras",
    "Minyak Goreng Curah": "Minyak goreng curah",
}
# PIHPS province id -> name in the GeoJSON
GEO_NAME = {
    1: "DI. ACEH", 2: "SUMATERA UTARA", 3: "SUMATERA BARAT", 4: "RIAU", 5: "KEPULAUAN RIAU", 6: "JAMBI",
    7: "BENGKULU", 8: "SUMATERA SELATAN", 9: "BANGKA BELITUNG", 10: "LAMPUNG", 11: "BANTEN", 12: "JAWA BARAT",
    13: "DKI JAKARTA", 14: "JAWA TENGAH", 15: "DAERAH ISTIMEWA YOGYAKARTA", 16: "JAWA TIMUR", 17: "BALI",
    18: "NUSATENGGARA BARAT", 19: "NUSA TENGGARA TIMUR", 20: "KALIMANTAN BARAT", 21: "KALIMANTAN SELATAN",
    22: "KALIMANTAN TENGAH", 23: "KALIMANTAN TIMUR", 24: "KALIMANTAN UTARA", 25: "GORONTALO",
    26: "SULAWESI SELATAN", 27: "SULAWESI TENGGARA", 28: "SULAWESI TENGAH", 29: "SULAWESI UTARA",
    30: "SULAWESI BARAT", 31: "MALUKU", 32: "MALUKU UTARA", 33: "PAPUA", 34: "PAPUA BARAT",
}
STATUS_COLOR = {"Siaga": "#C0392B", "Waspada": "#E8A33D", "Normal": "#9BC9A8", "Tidak ada data": "#D5D5D5"}
STATUS_ORDER = {"Siaga": 0, "Waspada": 1, "Normal": 2, "Tidak ada data": 3}

st.set_page_config(page_title="Harga pangan: peringatan dini", layout="wide")

# Light styling only: a readable column width, card-like metrics, calmer headings. Colours use rgba so they work
# in both the light and the dark Streamlit theme.
st.markdown(
    """
<style>
.block-container {max-width: 1100px; padding-top: 2.5rem;}
h1 {font-size: 2.1rem !important; line-height: 1.2 !important; letter-spacing: -0.01em;}
h3 {margin-top: 1.6rem !important;}
[data-testid="stMetric"] {
  background: rgba(127,127,127,0.08); border: 1px solid rgba(127,127,127,0.18);
  border-radius: 12px; padding: 14px 16px;
}
[data-testid="stMetricValue"] {font-size: 2rem;}
[data-testid="stAlert"] {border-radius: 10px;}
[data-testid="stExpander"] details {border-radius: 10px;}
.legend-chip {display:inline-flex; align-items:center; gap:6px; margin-right:16px; font-size:0.9rem;}
.legend-chip span {width:12px; height:12px; border-radius:3px; display:inline-block;}
</style>
""",
    unsafe_allow_html=True,
)


@st.cache_data(ttl=600)
def load_table(path: str, mtime: float) -> pd.DataFrame:
    return pd.read_parquet(path)


@st.cache_data
def load_geo(path: str) -> dict:
    return json.loads(Path(path).read_text())


BULAN = ["Januari", "Februari", "Maret", "April", "Mei", "Juni", "Juli", "Agustus", "September", "Oktober", "November", "Desember"]


def centroids(geo: dict) -> dict:
    """Label point per province: the mean of the vertices of its largest polygon (good enough for a text label)."""
    out = {}
    for f in geo["features"]:
        g = f["geometry"]
        polys = [g["coordinates"]] if g["type"] == "Polygon" else g["coordinates"]
        ring = max((p[0] for p in polys), key=len)
        out[f["properties"]["Propinsi"]] = (sum(x for x, _ in ring) / len(ring), sum(y for _, y in ring) / len(ring))
    return out


def tanggal(d: pd.Timestamp) -> str:
    return f"{d.day} {BULAN[d.month - 1]} {d.year}"


def rupiah(x: float) -> str:
    return "-" if pd.isna(x) else "Rp " + f"{x:,.0f}".replace(",", ".")


def persen(x: float, sign: bool = True) -> str:
    if pd.isna(x):
        return "-"
    s = f"{x * 100:+.0f}%" if sign else f"{x * 100:.0f}%"
    return s.replace("+0%", "0%").replace("-0%", "0%")


if not PRED.exists():
    st.warning("Belum ada prediksi. Jalankan `uv run python flows/daily.py` dulu.")
    st.stop()

pred = load_table(str(PRED), PRED.stat().st_mtime).copy()
clean = load_table(str(CLEAN), CLEAN.stat().st_mtime)
meta = json.loads(META.read_text())
threshold = meta["threshold"]
day = pred["date"].max()

# Status in plain words. Siaga = the model's alert (about 10 a day across Indonesia in validation).
# Waspada = at least half of that cut-off: not an alert, but worth watching.
pred["commodity"] = pred["commodity"].astype(str)
pred["komoditas"] = pred["commodity"].map(NAMES).fillna(pred["commodity"])
pred["provinsi"] = pred["province_id"].map(PROVINCES)
pred["status"] = np.select([pred["risk"] >= threshold, pred["risk"] >= threshold / 2], ["Siaga", "Waspada"], "Normal")
pred["naik_seminggu"] = np.expm1(pred["ret_5"])

# today's price can be missing (holiday, flagged day): fall back to the last usable price
last = clean[clean["usable"]].sort_values("date").groupby(["province_id", "commodity"]).tail(1)
last = last.set_index(["province_id", "commodity"])["price"]
idx = pd.MultiIndex.from_frame(pred[["province_id", "commodity"]])
pred["harga"] = pred["obs"].fillna(pd.Series(last.reindex(idx).to_numpy(), index=pred.index))

siaga = pred[pred["status"] == "Siaga"]
prec = meta["validation"]["precision_at_threshold"]
rec = meta["validation"]["recall_at_threshold"]

# --- header --------------------------------------------------------------------------------------------
st.title("Harga pangan mana yang berisiko naik tajam?")
st.markdown(
    f"Perkiraan untuk **dua minggu ke depan** (10 hari kerja), dihitung dari harga pasar tradisional yang dikumpulkan "
    f"Bank Indonesia (PIHPS). Data terakhir: **{tanggal(day)}**."
)
if DEMO:
    st.caption(
        "Versi demo memakai data yang disimpan sampai tanggal di atas. Versi lengkapnya memperbarui data dan "
        "perkiraan setiap hari kerja."
    )

# --- 1. today in one paragraph ---------------------------------------------------------------------------
st.subheader("Ringkasan hari ini")
if siaga.empty:
    st.success("Tidak ada komoditas berstatus Siaga hari ini.")
else:
    per_kom = siaga.groupby("komoditas")["provinsi"].apply(list).sort_values(key=lambda s: -s.str.len())
    top_kom, top_prov = per_kom.index[0], per_kom.iloc[0]
    contoh = ", ".join(top_prov[:4]) + (f", dan {len(top_prov) - 4} provinsi lain" if len(top_prov) > 4 else "")
    lainnya = [f"{k.lower()} ({len(v)})" for k, v in per_kom.iloc[1:4].items()]
    kalimat = (
        f"Ada **{len(siaga)} peringatan Siaga di {siaga['provinsi'].nunique()} provinsi**. "
        f"Yang paling banyak: **{top_kom.lower()}** di {len(top_prov)} provinsi ({contoh})."
    )
    if lainnya:
        kalimat += " Disusul " + ", ".join(lainnya) + "."
    st.markdown(kalimat)

c1, c2, c3 = st.columns(3)
c1.metric("Peringatan Siaga", len(siaga))
c2.metric("Provinsi dengan Siaga", siaga["provinsi"].nunique())
c3.metric("Waspada", int((pred["status"] == "Waspada").sum()), help="Belum Siaga, tapi peluangnya sudah setengah jalan.")

with st.expander("Apa arti Siaga, Waspada, dan Normal?"):
    st.markdown(
        f"""
- **Siaga**: model melihat tanda-tanda harga komoditas ini bisa **naik tajam dalam dua minggu**. Ini daftar yang
  sebaiknya dicek lebih dulu.
- **Waspada**: belum sampai Siaga, tapi tandanya sudah mulai terlihat.
- **Normal**: tidak ada tanda kenaikan tajam.

"Naik tajam" berbeda per komoditas, karena harga cabai memang naik-turun jauh lebih liar daripada beras:

| Komoditas | Dianggap naik tajam kalau naik lebih dari |
|---|---|
| Cabai rawit merah | 45% |
| Cabai merah keriting | 35% |
| Bawang merah, bawang putih | 20% |
| Daging ayam ras | 15% |
| Telur ayam ras | 10% |
| Beras medium, minyak goreng curah | 5% |

**Seberapa bisa dipercaya?** Saat diuji pada data tahun {meta['validation']['year']}, sekitar **{max(1, round(prec * 5))} dari 5**
peringatan Siaga benar-benar diikuti kenaikan tajam, dan sekitar **{max(1, round(rec * 3))} dari 3** kenaikan tajam berhasil
diperingatkan lebih dulu. Artinya ini alat bantu untuk memilih apa yang perlu diperhatikan, bukan ramalan pasti.
"""
    )

# --- 2. every province x commodity at once ---------------------------------------------------------------
SHORT = {
    "Cabai merah keriting": "Cabai keriting", "Cabai rawit merah": "Cabai rawit", "Bawang merah": "Bawang merah",
    "Bawang putih": "Bawang putih", "Beras medium": "Beras", "Daging ayam ras": "Ayam", "Telur ayam ras": "Telur",
    "Minyak goreng curah": "Minyak goreng",
}
st.subheader("Semua provinsi dan komoditas")
st.markdown(
    "".join(f'<span class="legend-chip"><span style="background:{c}"></span>{k}</span>'
            for k, c in [("Siaga", "#C0392B"), ("Waspada", "#E8A33D"), ("Normal", "rgba(127,127,127,0.35)")]),
    unsafe_allow_html=True,
)
g = pred.assign(kolom=pred["komoditas"].map(SHORT)).pivot_table(index="provinsi", columns="kolom", values="status", aggfunc="first")
g = g.reindex(columns=[c for c in SHORT.values() if c in g.columns]).fillna("–")
n_siaga_kol = (g == "Siaga").sum()
g["Total"] = (g == "Siaga").sum(axis=1)
g["_w"] = (g == "Waspada").sum(axis=1)
g = g.sort_values(["Total", "_w"], ascending=False).drop(columns="_w")
semua = st.toggle("Tampilkan semua 34 provinsi", value=False)
if not semua:
    g = g[(g.drop(columns="Total").isin(["Siaga", "Waspada"])).any(axis=1)]
# the header carries how many provinces are on Siaga for that commodity
g = g.rename(columns={c: f"{c} ({n_siaga_kol[c]})" for c in n_siaga_kol.index})
g.index.name = "Provinsi"
g.columns.name = None
g = g[["Total"] + [c for c in g.columns if c != "Total"]]  # the count first, visible without scrolling


def sel(v: str) -> str:
    # Normal stays quiet so Siaga and Waspada stand out
    if v == "Siaga":
        return "background-color: #C0392B; color: #ffffff; font-weight: 600"
    if v == "Waspada":
        return "background-color: #E8A33D; color: #1a1a1a; font-weight: 600"
    return "color: rgba(127,127,127,0.85)"


st.dataframe(
    g.style.map(sel, subset=[c for c in g.columns if c != "Total"]),
    width="stretch", height=min(36 * (len(g) + 1) + 4, 700),
    column_config={"Total": st.column_config.NumberColumn("Total", width="small", help="Jumlah komoditas berstatus Siaga di provinsi ini")},
)
st.caption(
    "Kolom Total: jumlah komoditas berstatus Siaga di provinsi itu. Angka dalam kurung di judul kolom: jumlah provinsi berstatus Siaga untuk komoditas itu. "
    + ("" if semua else "Provinsi yang semua komoditasnya Normal disembunyikan; nyalakan tombol di atas untuk melihatnya.")
)

# --- 3. map per commodity --------------------------------------------------------------------------------
st.subheader("Peta per komoditas")
urut = siaga["komoditas"].value_counts().index.tolist()
pilihan = urut + [k for k in NAMES.values() if k not in urut]
kom = st.selectbox("Pilih komoditas", pilihan, index=0)

geo = load_geo(str(GEO))
CENTROIDS = centroids(geo)
m = pd.DataFrame({"province_id": list(GEO_NAME), "geo": list(GEO_NAME.values())})
m["provinsi"] = m["province_id"].map(PROVINCES)
m = m.merge(pred[pred["komoditas"] == kom][["province_id", "status", "harga", "naik_seminggu"]], on="province_id", how="left")
m["status"] = m["status"].fillna("Tidak ada data")
m["harga_txt"] = m["harga"].map(rupiah)
m["naik_txt"] = m["naik_seminggu"].map(persen)

# Plotly choropleth_map (MapLibre) on a Carto basemap that follows the Streamlit theme, so the sea, coastline and
# neighbouring countries give context. Names are written on Siaga provinces; clicking a province selects it below.
dark = (st.context.theme.type or "light") == "dark"
fig = px.choropleth_map(
    m, geojson=geo, locations="geo", featureidkey="properties.Propinsi", color="status",
    color_discrete_map=STATUS_COLOR, category_orders={"status": list(STATUS_COLOR)},
    custom_data=["provinsi", "status", "harga_txt", "naik_txt"],
    map_style="carto-darkmatter-nolabels" if dark else "carto-positron-nolabels",
    center={"lat": -2.4, "lon": 117.9}, zoom=3.55, opacity=0.88,
)
fig.update_traces(
    marker_line_color="#111111" if dark else "#ffffff", marker_line_width=0.7,
    hovertemplate="<b>%{customdata[0]}</b><br>Status: %{customdata[1]}<br>Harga: %{customdata[2]} per kg"
    "<br>Seminggu terakhir: %{customdata[3]}<extra></extra>",
)
lab = m[m["status"] == "Siaga"].assign(lat=lambda d: d["geo"].map(lambda g: CENTROIDS[g][1]),
                                       lon=lambda d: d["geo"].map(lambda g: CENTROIDS[g][0]))
fig.add_trace(go.Scattermap(
    lat=lab["lat"], lon=lab["lon"], mode="text", text=lab["provinsi"], hoverinfo="skip", showlegend=False,
    textfont=dict(size=11, color="#ffffff" if dark else "#1a1a1a"),
))
fig.update_layout(
    height=460, margin=dict(l=0, r=0, t=0, b=0), paper_bgcolor="rgba(0,0,0,0)", legend_title_text="",
    legend=dict(orientation="h", y=0.02, x=0.01, bgcolor="rgba(0,0,0,0.35)" if dark else "rgba(255,255,255,0.75)"),
)
event = st.plotly_chart(
    fig, width="stretch", key="peta", on_select="rerun", selection_mode="points",
    config={"scrollZoom": False, "displayModeBar": False},  # page scroll must not zoom the map
)
klik = [pt.get("customdata", [None])[0] for pt in (event.selection.points if event else []) if pt.get("customdata")]
if klik and klik[0] != st.session_state.get("_klik_terakhir"):
    st.session_state["_klik_terakhir"] = klik[0]
    st.session_state["prov_pilih"] = klik[0]  # read by the province selector below

n_siaga = int((m["status"] == "Siaga").sum())
st.caption(
    f"{kom}: {n_siaga} provinsi Siaga, {int((m['status'] == 'Waspada').sum())} Waspada. "
    "Arahkan kursor ke provinsi untuk melihat harga dan kenaikannya, atau klik untuk membuka detailnya di bawah."
)

# --- 4. my province --------------------------------------------------------------------------------------
st.subheader("Cek provinsimu")
daftar = sorted(PROVINCES.values())
st.session_state.setdefault("prov_pilih", "Jawa Timur")
prov = st.selectbox("Pilih provinsi", daftar, key="prov_pilih")
p = pred[pred["provinsi"] == prov].copy()
p["_o"] = p["status"].map(STATUS_ORDER)
p = p.sort_values(["_o", "risk"], ascending=[True, False])

for _, r in p[p["status"] != "Normal"].iterrows():
    naik = f"{'naik' if r['naik_seminggu'] >= 0 else 'turun'} {persen(abs(r['naik_seminggu']), sign=False)} dalam seminggu terakhir"
    batas = persen(r["spike_threshold"], sign=False)
    teks = (
        f"**{r['komoditas']}**: harga sekarang {rupiah(r['harga'])} per kg, {naik}. "
        + (f"Ada tanda harga bisa naik lebih dari {batas} dalam dua minggu." if r["status"] == "Siaga"
           else f"Tanda kenaikan lebih dari {batas} mulai terlihat, tapi belum kuat.")
    )
    (st.error if r["status"] == "Siaga" else st.warning)(teks)
if (p["status"] == "Normal").all():
    st.success(f"Semua komoditas di {prov} berstatus Normal hari ini.")

tabel = p[["komoditas", "status", "harga", "naik_seminggu"]].rename(
    columns={"komoditas": "Komoditas", "status": "Status", "harga": "Harga per kg", "naik_seminggu": "Seminggu terakhir"}
)
tabel["Harga per kg"] = tabel["Harga per kg"].map(rupiah)
tabel["Seminggu terakhir"] = tabel["Seminggu terakhir"].map(persen)
st.dataframe(
    tabel.style.map(sel, subset=["Status"]),
    hide_index=True, width="stretch",
)

# price history for one commodity in that province, with the spike line drawn on it
kom2 = st.selectbox("Lihat riwayat harga", p["komoditas"].tolist(), key="riwayat")
raw = {v: k for k, v in NAMES.items()}.get(kom2, kom2)
pid = {v: k for k, v in PROVINCES.items()}[prov]
s = clean[(clean["province_id"] == pid) & (clean["commodity"] == raw) & clean["usable"]].sort_values("date")
s = s[s["date"] >= day - pd.Timedelta(days=180)]
row = p[p["komoditas"] == kom2].iloc[0]
fig2 = go.Figure()
fig2.add_scatter(x=s["date"], y=s["price"], mode="lines", line=dict(width=2.4, color="#4A90C2"), name="Harga",
                 hovertemplate="%{x|%d %b %Y}<br>Rp %{y:,.0f}<extra></extra>")
if not s.empty:
    fig2.add_scatter(x=[s["date"].iloc[-1]], y=[s["price"].iloc[-1]], mode="markers+text", marker=dict(size=9, color="#4A90C2"),
                     text=[f"Hari ini {rupiah(s['price'].iloc[-1])}"], textposition="middle left", hoverinfo="skip")
if pd.notna(row["harga"]):
    garis = round(row["harga"] * (1 + row["spike_threshold"]), -2)
    fig2.add_hline(y=garis, line_dash="dash", line_color=STATUS_COLOR["Siaga"],
                   annotation_text=f"Batas naik tajam: {rupiah(garis)}", annotation_position="top left")
fig2.update_layout(height=340, margin=dict(l=0, r=0, t=30, b=0), yaxis_title="Rupiah per kg", showlegend=False,
                   yaxis_tickformat=",.0f", separators=",.")
st.plotly_chart(fig2, width="stretch")
st.caption(
    f"Enam bulan terakhir. Garis putus-putus: kalau dalam dua minggu harga melewati garis ini, itu dihitung kenaikan "
    f"tajam untuk {kom2.lower()}. Hari libur dan data yang janggal tidak digambar."
)

# --- 5. for the curious ----------------------------------------------------------------------------------
with st.expander("Detail teknis"):
    st.markdown(
        f"Model LightGBM, dilatih dengan data sampai {meta['trained_through']}. Peringatan Siaga muncul kalau skor "
        f"model ≥ {threshold:.3f}, ambang yang menghasilkan sekitar 10 peringatan per hari kerja. Di validasi tahun "
        f"{meta['validation']['year']}: PR-AUC {meta['validation']['pr_auc']:.3f}, presisi {prec:.0%}, recall {rec:.0%}. "
        "Kode dan cara kerjanya ada di [GitHub](https://github.com/nopal-fz/Food-Price-Early-Warning)."
    )
    heat = pred.pivot_table(index="provinsi", columns="komoditas", values="risk", observed=True)
    heat = heat.loc[heat.max(axis=1).sort_values(ascending=False).index]
    fig3 = go.Figure(go.Heatmap(z=heat.values, x=heat.columns, y=heat.index, colorscale="Reds", zmin=0, zmax=max(0.3, float(np.nanmax(heat.values))),
                                hovertemplate="%{y}<br>%{x}<br>skor %{z:.3f}<extra></extra>"))
    fig3.update_layout(height=max(400, 20 * len(heat)), margin=dict(l=0, r=0, t=10, b=0))
    st.plotly_chart(fig3, width="stretch")
    if DRIFT.exists():
        d = json.loads(DRIFT.read_text())
        st.caption(
            f"Cek perubahan pola data ({d['window'][0]} sampai {d['window'][1]}): "
            + ("perlu latih ulang, " + "; ".join(d["reasons"]) if d["retrain"] else "stabil, belum perlu latih ulang.")
        )

st.caption("Batas provinsi: peta-indonesia-geojson (MIT). Data harga: PIHPS Nasional, Bank Indonesia.")
