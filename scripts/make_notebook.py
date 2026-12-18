"""Builds and executes notebooks/01_data_quality.ipynb from the cells below.

    uv run python scripts/make_notebook.py
"""

from pathlib import Path

import nbformat as nbf
from nbclient import NotebookClient

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell

cells = [
    md("# Kualitas data PIHPS\n\nSebelum ada model, cek dulu seberapa berantakan datanya: sel kosong, hari libur, "
       "jeda survei Lebaran, outlier, dan provinsi yang datanya bolong. Semua angka di sini dibaca dari "
       "`data/clean/prices.parquet` hasil `python -m fpew.clean.build`."),
    code("import pandas as pd\nimport matplotlib.pyplot as plt\nfrom fpew.ingest.provinces import PROVINCES\n"
         "from fpew.features.build import COMMODITIES, THRESHOLDS\n\n"
         "plt.rcParams.update({'figure.dpi': 110, 'axes.spines.top': False, 'axes.spines.right': False})\n"
         "df = pd.read_parquet('../data/clean/prices.parquet')\n"
         "df['provinsi'] = df['province_id'].map(PROVINCES)\n"
         "print(f\"{len(df):,} baris | {df.province_id.nunique()} provinsi | {df.commodity.nunique()} komoditas | \"\n"
         "      f\"{df.date.min():%Y-%m-%d} sampai {df.date.max():%Y-%m-%d}\")"),
    md("## Ringkasan per komoditas\n\n`missing` = sel kosong atau \"-\" di tabel BI. `frozen` = hari yang ikut jeda survei "
       "(semua komoditas di satu provinsi tidak berubah 3 hari atau lebih). `outlier` = lompatan yang langsung balik lagi."),
    code("from fpew.clean.build import quality_report\nquality_report(df)"),
    md("## Data kosong per provinsi dan tahun\n\nBolong yang mengumpul di satu provinsi atau satu tahun lebih berbahaya "
       "daripada bolong acak, karena model bisa salah belajar pola dari situ."),
    code("miss = df.assign(tahun=df.date.dt.year).pivot_table(index='provinsi', columns='tahun', values='price',\n"
         "                                                   aggfunc=lambda s: s.isna().mean() * 100)\n"
         "fig, ax = plt.subplots(figsize=(8, 9))\n"
         "im = ax.imshow(miss.values, cmap='Reds', vmin=0, vmax=max(20, miss.values.max()), aspect='auto')\n"
         "ax.set_yticks(range(len(miss)), miss.index, fontsize=8); ax.set_xticks(range(miss.shape[1]), miss.columns)\n"
         "fig.colorbar(im, ax=ax, label='% sel kosong'); ax.set_title('Persentase sel kosong')\nplt.tight_layout()"),
    code("miss.round(1).sort_values(miss.columns[-1], ascending=False).head(8)"),
    md("## Jeda survei Lebaran\n\nContoh Jawa Timur 2024: harga semua komoditas datar 8 sampai 15 April, lalu lompat. "
       "Kalau hari beku ini ikut dipakai, model belajar \"harga diam lalu melonjak\" padahal yang diam itu surveinya."),
    code("jt = df[(df.province_id == 16) & df.date.between('2024-03-25', '2024-04-30') &\n"
         "        df.commodity.isin(['Bawang Merah Ukuran Sedang', 'Cabai Rawit Merah', 'Daging Ayam Ras Segar'])]\n"
         "fig, ax = plt.subplots(figsize=(9, 3.5))\n"
         "for c, g in jt.groupby('commodity'):\n"
         "    ax.plot(g.date, g.price / g.price.iloc[0], lw=2, label=c)\n"
         "fz = jt[jt.frozen].date\n"
         "if len(fz):\n"
         "    ax.axvspan(fz.min(), fz.max(), color='0.85', label='ditandai beku')\n"
         "ax.set_ylabel('harga / harga awal'); ax.legend(frameon=False, fontsize=8); plt.tight_layout()"),
    code("fr = df[df.frozen].assign(tahun=df.date.dt.year).groupby(['tahun'])[['province_id']].nunique()\n"
         "fr.columns = ['provinsi dengan hari beku']; fr"),
    md("Hari beku baru muncul mulai 2022. Sebelumnya, hari libur di tabel BI berupa sel kosong (Jawa Timur: 5 sampai "
       "7 Juni 2019 dan 12 sampai 14 Mei 2021 kosong semua). Mulai 2022 BI mengisi hari libur dengan harga terakhir, "
       "jadi kelihatannya seperti harga yang diam. Dua bentuk ini berbeda, tapi efeknya sama: bukan observasi pasar, "
       "jadi dua-duanya tidak dipakai untuk fitur dan label."),
    md("## Outlier\n\nYang ditandai adalah lompatan tunggal yang jauh dari median 11 hari di sekitarnya. Kenaikan "
       "bertahap yang bertahan (lonjakan sungguhan) tidak kena, karena median ikut naik."),
    code("out = df[df.outlier].sort_values('date')\nprint(len(out), 'titik ditandai outlier')\n"
         "out.sample(min(8, len(out)), random_state=0)[['date', 'provinsi', 'commodity', 'price']]"),
    code("row = out[out.commodity.isin(COMMODITIES)].iloc[len(out[out.commodity.isin(COMMODITIES)]) // 2]\n"
         "s = df[(df.province_id == row.province_id) & (df.commodity == row.commodity) &\n"
         "       df.date.between(row.date - pd.Timedelta(days=40), row.date + pd.Timedelta(days=40))]\n"
         "fig, ax = plt.subplots(figsize=(9, 3))\nax.plot(s.date, s.price, lw=1.5)\n"
         "ax.scatter(s[s.outlier].date, s[s.outlier].price, color='crimson', zorder=3, label='outlier')\n"
         "ax.set_title(f'{row.provinsi}, {row.commodity}'); ax.legend(frameon=False); plt.tight_layout()"),
    md("## Seberapa sering harga melonjak\n\nAmbang lonjakan dibuat per komoditas (persentil 95 kenaikan 10 hari kerja "
       "di 2018 sampai 2020). Pakai ambang tetap 10% bikin cabai \"melonjak\" di hampir 3 dari 10 hari, sementara beras "
       "hampir tidak pernah."),
    code("feat = pd.read_parquet('../data/features/features.parquet')\n"
         "rate = feat.assign(tahun=feat.date.dt.year).groupby(['commodity', 'tahun'], observed=True)['label'].mean().unstack()\n"
         "rate.insert(0, 'ambang', pd.Series(THRESHOLDS))\n(rate.drop(columns='ambang') * 100).round(1).assign(ambang=rate['ambang'])"),
    md("## Catatan untuk tahap berikutnya\n\n"
       "- Hari beku dan outlier tidak dibuang dari tabel, cuma diberi flag `usable = False`. Fitur dan label hanya "
       "memakai harga yang `usable`.\n"
       "- Bolong pendek (sampai 10 hari kerja) diisi harga terakhir untuk fitur. Bolong lebih panjang dibiarkan kosong.\n"
       "- Data hari terakhir sering masih direvisi BI, jadi flow harian selalu mengambil ulang 14 hari terakhir."),
]

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3"}})
NotebookClient(nb, timeout=600, kernel_name="python3", resources={"metadata": {"path": "notebooks"}}).execute()
Path("notebooks/01_data_quality.ipynb").write_text(nbf.writes(nb))
print("notebooks/01_data_quality.ipynb")
