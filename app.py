"""Dashboard keputusan harga emas — Lab Data Sains Kelompok 10.
Deskriptif -> Diagnostik -> Prediktif -> Preskriptif. Data diambil otomatis setiap dibuka.

Logika analisis ada di src/analisis.py (Tahap 2-3), src/risiko.py (prediktif), src/prescriptive.py (preskriptif)
dan sama dengan notebook di folder notebooks/."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.linear_model import LinearRegression

from src import analisis as A
from src import risiko as R
from src.data import build_dataset, load_raw
from src.prescriptive import backtest, rekomendasi_jangka_panjang, rekomendasi_trader

st.set_page_config(page_title="Dashboard Keputusan Emas", page_icon="🪙", layout="wide")

GOLD, BLUE, RED, GREY, GREEN = "#F2B134", "#4F9DFF", "#F0605D", "#9AA5B1", "#34C38F"
RED_FILL = "rgba(240, 96, 93, 0.35)"
FAKTOR = {"Dolar": "Indeks dolar AS (broad)", "RealYield": "Real yield 10Y (%)", "VIX": "VIX", "CPI_YoY": "Inflasi CPI YoY (%)"}


# ---------------------------------------------------------------- data & analisis (otomatis, cache 1 jam)
@st.cache_data(ttl=3600, show_spinner="Mengambil data terbaru dari Yahoo Finance & FRED…")
def muat():
    return build_dataset(load_raw())


@st.cache_data(ttl=3600, show_spinner="Menghitung analisis diagnostik & rezim…")
def analisis(kunci: str, awal: str, akhir: str):
    df, _ = muat()
    df = df.loc[awal:akhir]
    sama = A.tanggal_sama(df)
    chg1, chg20 = A.perubahan(sama, 1), A.perubahan(sama, 20)
    ry = A.rezim_realyield(df, sama)
    return {"chg1": chg1, "chg20": chg20, "kor": A.korelasi_statis(chg1, chg20), "lag": A.korelasi_lag(chg1),
            "vix": A.rezim_vix(sama), "ry": ry, "thn": A.korelasi_per_tahun(sama), "gab": A.rezim_gabungan(df, ry)}


@st.cache_data(ttl=3600, show_spinner="Menguji model prediksi (walk-forward) — sekitar 20 detik…")
def prediktif(kunci: str):
    df, _ = muat()
    return R.jalankan(df)


df, kual = muat()
kunci = f"{df.index.max().date()}-{len(df)}"

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.title("🪙 Dashboard Emas")
    profil = st.radio("Profil pengambil keputusan", ["Investor jangka panjang (nabung emas)", "Trader / investor jangka pendek"])
    jangka_panjang = profil.startswith("Investor")
    st.divider()
    awal_min, akhir_max = df.index.min().date(), df.index.max().date()
    PRESET = {"Seluruh data": None, "5 tahun terakhir": 5, "3 tahun terakhir": 3, "1 tahun terakhir": 1}
    pilih_rentang = st.selectbox("Rentang waktu", list(PRESET) + ["Pilih tanggal sendiri"],
                                 help="Berlaku untuk tab Deskriptif dan Diagnostik.")
    tgl_akhir = akhir_max
    if pilih_rentang == "Pilih tanggal sendiri":
        tgl_awal = st.date_input("Tanggal awal", value=max(awal_min, (pd.Timestamp(akhir_max) - pd.DateOffset(years=3)).date()),
                                 min_value=awal_min, max_value=akhir_max, format="YYYY-MM-DD")
        tgl_akhir = st.date_input("Tanggal akhir", value=akhir_max, min_value=awal_min, max_value=akhir_max, format="YYYY-MM-DD")
    elif PRESET[pilih_rentang] is None:
        tgl_awal = awal_min
    else:
        tgl_awal = max(awal_min, (pd.Timestamp(akhir_max) - pd.DateOffset(years=PRESET[pilih_rentang])).date())
    st.caption("Berlaku untuk tab 1 (Deskriptif) dan 2 (Diagnostik). Tab Prediktif & Preskriptif selalu memakai seluruh data: "
               "model butuh riwayat panjang dan saran memakai kondisi terbaru.")
    st.divider()
    if st.button("🔄 Perbarui data sekarang", width="stretch"):
        st.cache_data.clear()
        st.rerun()
    st.caption(f"Data emas terakhir: **{kual['akhir']}** (umur {kual['usia_data_hari']} hari)")
    st.caption("Otomatis diperbarui tiap dibuka (cache 1 jam).")
    st.divider()
    st.caption("⚠️ Alat bantu belajar & analisis, bukan nasihat investasi. Harga emas = kontrak berjangka GC=F (USD/oz).")

st.title("Analisis & Keputusan Harga Emas")
st.caption("Emas (GC=F) + dolar AS, real yield, VIX, inflasi AS · Kelompok 10 Lab Data Sains")

t1, t2, t3, t4, t5 = st.tabs(["1 · Deskriptif", "2 · Diagnostik", "3 · Prediktif", "4 · Preskriptif", "Data & kualitas"])
c = df["Close"]                      # seluruh data (tab Prediktif & Preskriptif)
ret = c.pct_change()
if tgl_awal >= tgl_akhir:
    st.sidebar.warning("Tanggal awal harus sebelum tanggal akhir. Memakai seluruh data.")
    tgl_awal, tgl_akhir = awal_min, akhir_max
dff = df.loc[str(tgl_awal):str(tgl_akhir)]
if len(dff) < 250:
    st.sidebar.warning("Rentang terlalu pendek (minimal ±1 tahun bursa, ±250 hari) agar analisis bermakna. Memakai seluruh data.")
    dff = df
cf = dff["Close"]                    # data terfilter (tab Deskriptif & Diagnostik)
retf = cf.pct_change()
dg = analisis(kunci, str(dff.index.min().date()), str(dff.index.max().date()))
pr = prediktif(kunci)
pk = pr["prakiraan"]


def gaya_korelasi(tabel, fmt="{:.2f}"):
    return tabel.style.format(fmt).background_gradient(cmap="RdBu", vmin=-.6, vmax=.6)


# ================================================================= 1. DESKRIPTIF
with t1:
    st.subheader("Apa yang terjadi pada harga emas?")
    st.caption(f"Periode ditampilkan: **{dff.index.min().date()}** s/d **{dff.index.max().date()}** ({len(dff):,} hari bursa). "
               "Ubah lewat 'Rentang waktu' di sidebar.")
    last = cf.iloc[-1]

    def chg(days):
        return (last / cf.iloc[-1 - days] - 1) * 100 if len(cf) > days else np.nan

    dd = (last / cf.tail(252).max() - 1) * 100
    ew = R.ewma_vol(retf * 100)
    k = st.columns(5)
    k[0].metric("Harga akhir periode", f"${last:,.0f}", f"{chg(1):+.2f}% hari terakhir")
    k[1].metric("1 bulan terakhir", f"{chg(21):+.1f}%")
    k[2].metric("1 tahun terakhir", f"{chg(252):+.1f}%")
    k[3].metric("Jarak dari puncak 1 th", f"{dd:.1f}%")
    k[4].metric("Volatilitas (EWMA, tahunan)", f"{ew.iloc[-1]:.1f}%", f"rata-rata periode {ew.mean():.1f}%", delta_color="off")

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=dff.index, y=cf, name="Harga", line=dict(color=GOLD, width=2)))
    for w, col in ((50, BLUE), (200, GREY)):
        fig.add_trace(go.Scatter(x=dff.index, y=cf.rolling(w).mean(), name=f"MA{w}", line=dict(color=col, width=1.3, dash="dot")))
    fig.update_layout(height=380, margin=dict(t=20, b=10), yaxis_title="USD/oz", legend=dict(orientation="h"))
    st.plotly_chart(fig)

    thn = A.ringkasan_tahun(cf)
    a, b = st.columns(2)
    with a:
        yr = thn["Return tahun (%)"].round(1)
        fig = go.Figure(go.Bar(x=yr.index.astype(str), y=yr.values, marker_color=[GREEN if v >= 0 else RED for v in yr.values],
                               text=yr.values, textposition="outside"))
        fig.update_layout(title="Return per tahun (%)", height=320, margin=dict(t=40, b=10), yaxis_range=[min(yr.min() * 1.4, -5), max(yr.max() * 1.2, 5)])
        st.plotly_chart(fig)
    with b:
        draw = (cf / cf.cummax() - 1) * 100
        fig = go.Figure(go.Scatter(x=draw.index, y=draw, fill="tozeroy", line=dict(color=RED, width=1.2), fillcolor=RED_FILL))
        fig.update_layout(title="Penurunan dari puncak (drawdown, %)", height=320, margin=dict(t=40, b=10))
        st.plotly_chart(fig)
    st.dataframe(thn.round(1).T, width="stretch")
    st.caption("Return tahun dihitung dari hari bursa pertama ke terakhir di tahun itu pada periode terpilih (tahun di ujung rentang bisa belum penuh). "
               "Volatilitas = simpangan baku return harian × √252.")

    sr = A.statistik_return(retf * 100)
    st.markdown("##### Seperti apa sebaran return harian emas?")
    a, b = st.columns([1.3, 1])
    with a:
        x = retf.dropna() * 100
        xs = np.linspace(x.min(), x.max(), 300)
        pdf = np.exp(-0.5 * ((xs - x.mean()) / x.std()) ** 2) / (x.std() * np.sqrt(2 * np.pi))
        fig = go.Figure()
        fig.add_trace(go.Histogram(x=x, nbinsx=80, histnorm="probability density", marker_color=GOLD, opacity=.85, name="Return emas"))
        fig.add_trace(go.Scatter(x=xs, y=pdf, name="Distribusi normal", line=dict(color=BLUE, width=2.5)))
        fig.update_layout(title="Sebaran return harian (%) vs kurva normal", height=320, margin=dict(t=40, b=10), legend=dict(orientation="h"))
        st.plotly_chart(fig)
    with b:
        st.dataframe(pd.DataFrame({"Nilai": {
            "Rata-rata harian (%)": sr["rata"], "Std harian (%)": sr["std"], "Skewness": sr["skew"],
            "Excess kurtosis (normal = 0)": sr["kurtosis"], "Uji normalitas Jarque-Bera (p)": sr["jb_p"],
            "VaR 95% harian (%)": sr["var95"], "VaR 99% harian (%)": sr["var99"],
            "Hari turun > 2%": sr["turun2"], "Hari naik > 2%": sr["naik2"]}}).style.format("{:.3f}"), width="stretch")
        st.caption("Excess kurtosis jauh di atas 0 = ekor tebal: kejadian ekstrem lebih sering daripada yang diperkirakan kurva normal, "
                   "jadi ukuran risiko yang mengandaikan normal akan meremehkan risiko nyata.")
    rv = retf.rolling(20).std() * np.sqrt(252) * 100
    fig = go.Figure(go.Scatter(x=rv.index, y=rv, line=dict(color=BLUE, width=1.6)))
    fig.update_layout(title="Volatilitas bergulir 20 hari (tahunan, %)", height=280, margin=dict(t=40, b=10))
    st.plotly_chart(fig)
    st.info(f"Ringkasan: selama {len(dff):,} hari bursa, harga emas {'naik' if last >= cf.iloc[0] else 'turun'} dari ${cf.iloc[0]:,.0f} ke ${last:,.0f} ({(last / cf.iloc[0] - 1) * 100:,.0f}%). "
            f"Return harian rata-rata {sr['rata']:.3f}%, hari naik {(retf > 0).mean() * 100:.0f}%, hari terburuk {retf.min() * 100:.1f}%, terbaik {retf.max() * 100:+.1f}%.")

# ================================================================= 2. DIAGNOSTIK
with t2:
    st.subheader("Mengapa harga emas bergerak?")
    st.caption("Korelasi menunjukkan keterkaitan, bukan sebab-akibat. Yang dihitung adalah **perubahan** (bukan level, agar tidak menyesatkan karena tren) "
               "dan faktor memakai **tanggal yang sama** dengan emas.")
    st.caption(f"Periode analisis: **{dff.index.min().date()}** s/d **{dff.index.max().date()}** ({len(dff):,} hari bursa). Ubah lewat 'Rentang waktu' di sidebar.")
    chg1, kor = dg["chg1"], dg["kor"]
    s1, s2, s3, s4 = st.tabs(["Korelasi faktor", "Rezim volatilitas (VIX)", "Rezim real yield", "Stabilitas per tahun"])

    with s1:
        kh = kor.loc["Harian"]
        a, b = st.columns(2)
        with a:
            kk = kh["Pearson"].sort_values()
            fig = go.Figure(go.Bar(y=[FAKTOR[i] for i in kk.index], x=kk.values, orientation="h",
                                   marker_color=[RED if v < 0 else BLUE for v in kk.values], text=kk.round(3), textposition="outside"))
            fig.update_layout(title="Korelasi perubahan harian faktor vs emas", height=300, xaxis_range=[-.6, .6], margin=dict(t=40, b=10))
            st.plotly_chart(fig)
        with b:
            tampil = kor.copy()
            tampil["Signifikan (5%)"] = np.where(tampil["p (Pearson)"] < .05, "Ya", "Tidak")
            st.dataframe(tampil.style.format({"Pearson": "{:.3f}", "Spearman": "{:.3f}", "p (Pearson)": "{:.4f}", "p (Spearman)": "{:.4f}"}), width="stretch")
            Xf = chg1[list(FAKTOR)]
            Xs = (Xf - Xf.mean()) / Xf.std()
            r2 = LinearRegression().fit(Xs, chg1["Emas"]).score(Xs, chg1["Emas"])
            st.caption(f"Regresi berganda (4 faktor sekaligus): R² = {r2:.3f} → faktor-faktor ini menjelaskan sekitar {r2 * 100:.0f}% variasi harian emas; "
                       "sisanya dipengaruhi hal lain (berita, bank sentral, permintaan fisik, dll.). Pearson dan Spearman yang searah memperkuat kesimpulan.")

        st.markdown("##### Apakah hubungan berubah dari waktu ke waktu? (korelasi bergulir)")
        a, b = st.columns([2, 1])
        pilih = a.selectbox("Faktor", list(FAKTOR), format_func=FAKTOR.get)
        win = b.slider("Jendela (hari)", 30, 250, 126, 10)
        roll = chg1["Emas"].rolling(win).corr(chg1[pilih])
        fig = go.Figure(go.Scatter(x=roll.index, y=roll, line=dict(color=GOLD, width=1.8), name="Korelasi bergulir"))
        fig.add_hline(y=0, line_color="black", line_width=.8)
        fig.add_hline(y=float(kh.loc[pilih, "Pearson"]), line_color=RED, line_dash="dash", annotation_text="korelasi seluruh periode")
        fig.update_layout(height=300, yaxis_range=[-1, 1], margin=dict(t=20, b=10), yaxis_title=f"Emas vs {FAKTOR[pilih]}")
        st.plotly_chart(fig)
        ming = roll.dropna()
        st.caption(f"Korelasi bergulir berkisar {ming.min():.2f} sampai {ming.max():.2f}; negatif {(ming < 0).mean() * 100:.0f}% waktu. "
                   "Makin lebar rentangnya, makin tidak konstan hubungan itu.")

        st.markdown("##### Apakah faktor memimpin emas? (korelasi dengan jeda)")
        lag = dg["lag"].copy()
        lag.index = [FAKTOR[i] for i in lag.index]
        lag.columns = [f"Jeda {L} hari" for L in lag.columns]
        st.dataframe(lag.style.format("{:.3f}").background_gradient(cmap="RdBu", vmin=-.4, vmax=.4), width="stretch")
        st.caption("Jeda L = perubahan faktor L hari lalu vs emas hari ini. Nilai pada jeda > 0 mendekati 0: faktor jarang memprediksi emas dengan sendirinya.")

    with s2:
        v = dg["vix"]
        rs, uji, kv = v["ringkas"], v["uji"], v["korelasi"]
        st.caption("Rezim VIX: Rendah < 15 (tenang) · Sedang 15–25 · Tinggi > 25 (panik). Dipakai untuk melihat apakah perilaku emas berubah saat pasar panik.")
        a, b = st.columns(2)
        with a:
            fig = go.Figure(go.Bar(x=rs.index, y=rs["Volatilitas tahunan (%)"], marker_color=[GREEN, GREY, RED],
                                   text=rs["Volatilitas tahunan (%)"].round(1), textposition="outside"))
            fig.update_layout(title="Volatilitas tahunan emas per rezim VIX (%)", height=300, margin=dict(t=40, b=10))
            st.plotly_chart(fig)
        with b:
            st.dataframe(rs.style.format("{:.2f}", subset=[x for x in rs.columns if x != "Hari"]).format("{:.0f}", subset=["Hari"]), width="stretch")
        if np.isnan(uji["levene_p"]):
            st.info("Pada rentang tanggal ini hari dengan VIX rendah atau tinggi terlalu sedikit untuk diuji. Perlebar rentang tanggal di sidebar.")
        else:
            st.info(f"Saat VIX tinggi, volatilitas emas {uji['rasio_std']:.1f}× lebih besar daripada saat VIX rendah (uji Levene p = {uji['levene_p']:.4f}: "
                    f"risiko {'berbeda nyata' if uji['levene_p'] < .05 else 'tidak berbeda nyata'}). Rata-rata return harian "
                    f"{'berbeda' if uji['mw_p'] < .05 else 'tidak berbeda nyata'} (Mann-Whitney p = {uji['mw_p']:.2f}): "
                    "panik pasar membuat emas lebih bergejolak, belum tentu lebih naik.")
        st.markdown("**Apakah korelasi faktor berubah antar rezim?** (korelasi perubahan harian dengan emas)")
        st.dataframe(gaya_korelasi(kv), width="stretch")

    with s3:
        ry = dg["ry"]
        st.caption(f"Rezim ditentukan dari perubahan real yield 20 hari, dibagi tiga kelompok sama besar (batas {ry['batas'][0]:+.2f} dan {ry['batas'][1]:+.2f} poin persen). "
                   "**Selama** = emas pada jendela yang sama (diagnostik). **Setelah** = emas 20 hari berikutnya dengan informasi yang sudah diketahui (prediktif).")
        a, b = st.columns(2)
        for col, tbl, judul in ((a, ry["selama"], "Selama jendela 20 hari"), (b, ry["setelah"], "20 hari SETELAH rezim terdeteksi")):
            with col:
                fig = go.Figure(go.Bar(x=tbl.index, y=tbl["Rata-rata (%)"], marker_color=[GREEN, GREY, RED],
                                       text=tbl["Rata-rata (%)"].round(2), textposition="outside"))
                fig.update_layout(title=f"Return emas 20 hari — {judul}", height=300, margin=dict(t=40, b=10), yaxis_range=[-3, 4.5])
                fig.add_hline(y=0, line_color="black", line_width=.8)
                st.plotly_chart(fig)
        st.dataframe(pd.concat({"Selama jendela": ry["selama"], "Setelah rezim": ry["setelah"]}, axis=1).round(2), width="stretch")
        sel, set_ = ry["selama"], ry["setelah"]
        st.info(f"Selama real yield turun emas rata-rata {sel.loc['Turun', 'Rata-rata (%)']:+.2f}%, saat naik {sel.loc['Naik', 'Rata-rata (%)']:+.2f}% (hubungan kuat). "
                f"Tetapi 20 hari sesudahnya selisihnya hampir hilang ({set_.loc['Turun', 'Rata-rata (%)']:+.2f}% vs {set_.loc['Naik', 'Rata-rata (%)']:+.2f}%). "
                "Real yield bagus untuk **menjelaskan** gerak emas, kurang bagus untuk **meramalkannya**.")
        st.caption("Jendela 20 hari saling tumpang-tindih, jadi pengamatan efektif jauh lebih sedikit dari kolom 'Hari'; baca sebagai kecenderungan.")
        rata, nn = dg["gab"]
        st.markdown("**Gabungan dua rezim:** rata-rata return emas 20 hari ke depan (%) per kombinasi VIX × arah real yield")
        nn = nn.fillna(0)                                     # kombinasi tanpa hari sama sekali (rentang tanggal pendek)
        tampil = rata.map(lambda v: "–" if pd.isna(v) else f"{v:.2f}")
        tampil = tampil.where((nn >= 100) | (nn == 0), tampil + " *")
        tampil.index.name, tampil.columns.name = "VIX", "Real yield 20 hari"
        st.dataframe(tampil, width="stretch")
        st.caption("Tanda * = kurang dari 100 hari, terlalu sedikit untuk dipercaya. Jumlah hari per sel: "
                   + "; ".join(f"VIX {i} / RY {j}: {int(nn.loc[i, j])}" for i in nn.index for j in nn.columns) + ".")

    with s4:
        thn_k = dg["thn"]
        fig = go.Figure()
        for col, cl in (("r Emas~Dolar", BLUE), ("r Emas~RealYield", GOLD), ("r Emas~VIX", GREY)):
            fig.add_trace(go.Scatter(x=thn_k.index.astype(str), y=thn_k[col], name=col.replace("r Emas~", "Emas vs "), mode="lines+markers", line=dict(color=cl)))
        fig.add_hline(y=0, line_color="black", line_width=.8)
        fig.update_layout(title="Korelasi perubahan harian per tahun", height=320, yaxis_range=[-.8, .5], margin=dict(t=40, b=10), legend=dict(orientation="h"))
        st.plotly_chart(fig)
        st.dataframe(thn_k.round(2), width="stretch")
        t = thn_k["r Emas~RealYield"]
        st.caption(f"Korelasi emas–real yield berkisar {t.min():.2f} ({t.idxmin()}) sampai {t.max():.2f} ({t.idxmax()}). "
                   "Pada tahun ketika korelasinya hampir hilang, bandingkan dengan return emas di tahun itu: hubungan faktor tidak tetap, "
                   "ada pengaruh lain (misalnya pembelian bank sentral) yang tidak ada di data kita.")

# ================================================================= 3. PREDIKTIF
with t3:
    st.subheader("Apa yang mungkin terjadi?")
    arah, vol, rent = pr["arah"], pr["vol"], pr["rentang"]
    H = R.H
    lo, hi = pk["rentang80"]
    harga0 = pk["harga_terakhir"]
    k = st.columns(4)
    k[0].metric("Volatilitas diprakirakan", f"{pk['vol_ewma']:.1f}%/th", f"{pk['vol_ewma'] / pk['vol_rata_historis']:.1f}× rata-rata historis", delta_color="off")
    k[1].metric(f"Rentang 80% harga {H} hari", f"${harga0 * (1 + lo / 100):,.0f} – ${harga0 * (1 + hi / 100):,.0f}", f"{lo:+.1f}% s/d {hi:+.1f}%", delta_color="off")
    k[2].metric("Peluang historis naik", f"{pk['peluang_naik']:.0f}%", "base rate, bukan sinyal", delta_color="off")
    k[3].metric("Volatilitas dibanding sejarah", f"persentil {pk['vol_persentil']:.0f}", f"data per {pk['tanggal_data'].date()}", delta_color="off")

    if arah["ada_skill"]:
        st.success("Ada model arah yang mengalahkan baseline pada uji walk-forward (lihat tabel di bawah).")
    else:
        st.warning("**Temuan jujur:** pada uji walk-forward, tidak ada model arah (Ridge maupun Gradient Boosting) yang lebih akurat daripada menebak rata-rata historis. "
                   "Arah emas 1 bulan sulit diprediksi, jadi dashboard **tidak** menampilkan 'prediksi harga' tunggal. "
                   "Yang bisa diprakirakan dengan andal adalah **risiko**: seberapa lebar harga mungkin bergerak.")

    hist = c.tail(180)
    fut_date = pd.bdate_range(pk["tanggal_data"], periods=H + 1)[-1]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=hist.index, y=hist, name="Harga", line=dict(color=GOLD, width=2)))
    for yv_, nm in ((harga0 * (1 + lo / 100), "Batas bawah 80%"), (harga0 * (1 + hi / 100), "Batas atas 80%")):
        fig.add_trace(go.Scatter(x=[pk["tanggal_data"], fut_date], y=[harga0, yv_], name=nm, mode="lines", line=dict(color=BLUE, dash="dot")))
    fig.add_trace(go.Scatter(x=[fut_date, fut_date], y=[harga0 * (1 + lo / 100), harga0 * (1 + hi / 100)], name="Rentang 80%", mode="lines",
                             line=dict(color=BLUE, width=10), opacity=.25))
    fig.update_layout(height=340, margin=dict(t=20, b=10), legend=dict(orientation="h"), yaxis_title="USD/oz")
    st.plotly_chart(fig)
    st.caption(f"Rentang = kuantil 10%–90% dari return {H} hari historis yang distandarkan dengan volatilitas EWMA, lalu diskalakan ke volatilitas hari ini. "
               "Saat pasar tenang rentang menyempit, saat panik melebar. Bukan jaminan: kejutan besar bisa keluar dari rentang.")

    p1, p2, p3 = st.tabs(["Risiko (volatilitas)", "Arah (return 20 hari)", "Ketepatan rentang"])
    with p1:
        tb = vol["tabel"]
        st.markdown(f"**Perbandingan metode prakiraan volatilitas {H} hari** (walk-forward, makin kecil RMSE makin baik)")
        st.dataframe(tb.style.format({"RMSE (poin vol %)": "{:.2f}", "Korelasi dg vol sebenarnya": "{:.3f}", "Skill vs naif (%)": "{:+.1f}"})
                     .highlight_min(subset=["RMSE (poin vol %)"], color="#DCFCE7"), width="stretch")
        st.success(f"Terbaik: **{vol['terbaik']}**. " + ("VIX/faktor luar menambah akurasi." if vol["vix_menambah"] else
                   "VIX/faktor luar **tidak** menambah akurasi dibanding EWMA saja, jadi dipakai model yang paling sederhana."))
        mk = vol["mask"]
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=mk[mk].index, y=pr["P"]["yb"][mk], name="Volatilitas sebenarnya", line=dict(color="black", width=1.3)))
        fig.add_trace(go.Scatter(x=mk[mk].index, y=vol["kandidat"][R.EWMA][mk], name="Prakiraan EWMA", line=dict(color=BLUE, width=1)))
        fig.add_trace(go.Scatter(x=mk[mk].index, y=vol["kandidat"][R.NAIF][mk], name="Naif", line=dict(color=GREY, width=1), opacity=.7))
        fig.update_layout(height=300, margin=dict(t=20, b=10), yaxis_title="Volatilitas tahunan (%)", legend=dict(orientation="h"))
        st.plotly_chart(fig)
        pt = vol["per_tahun"]
        st.caption(f"EWMA lebih baik dari naif di {int(pt['EWMA lebih baik dari naif?'].sum())} dari {len(pt)} tahun uji. "
                   "Prakiraan meleset saat kejutan (mis. awal 2020): EWMA bereaksi setelah lonjakan, bukan sebelumnya.")
    with p2:
        ta = arah["tabel"]
        st.markdown(f"**Perbandingan model arah** (return {H} hari, walk-forward). R² luar-sampel > 0 berarti mengalahkan baseline.")
        st.dataframe(ta.style.format("{:.3f}", na_rep="–"), width="stretch")
        st.caption("Akurasi arah baseline = persentase 20 hari yang memang naik (menebak 'naik terus'). Model hanya layak dipakai bila mengalahkannya; "
                   "IC (korelasi peringkat) mendekati 0 berarti tidak ada kemampuan membedakan.")
    with p3:
        st.dataframe(rent["kalib"].style.format("{:.1f}"), width="stretch")
        st.dataframe(rent["per_rezim"].style.format("{:.1f}", subset=[x for x in rent["per_rezim"].columns if x != "Hari"]).format("{:.0f}", subset=["Hari"]), width="stretch")
        st.caption("Rentang 80% yang baik memuat kenyataan ±80% waktu. Rentang adaptif lebih mendekati target dan lebih konsisten antar kondisi pasar "
                   "dibanding rentang tetap, tetapi masih sedikit terlalu sempit (cakupan di bawah 80%).")

# ================================================================= 4. PRESKRIPTIF
with t4:
    st.subheader("Apa yang sebaiknya dilakukan?")
    st.caption(f"Profil: **{profil}**. Rekomendasi berbasis aturan transparan + prakiraan risiko; bukan nasihat investasi.")
    if jangka_panjang:
        anggaran = st.number_input("Anggaran nabung emas per bulan (USD)", 50.0, 1_000_000.0, 200.0, 50.0)
        rec = rekomendasi_jangka_panjang(df, pk, anggaran)
        rz = rec["rezim"]
        st.info(f"**Saran bulan ini: {rec['aksi']}** — tanpa menebak arah harga; atur *cara* membelinya sesuai kondisi risiko.")
        k = st.columns(4)
        k[0].metric("Jumlah beli bulan ini", f"${rec['jumlah']:,.0f}")
        k[1].metric("Bagi jadi", f"{rec['tahap']} kali", f"${rec['per_tahap']:,.0f} per pembelian", delta_color="off")
        k[2].metric("Kondisi risiko", rz["nama"], f"berdasarkan {rz['sumber']}", delta_color="off")
        k[3].metric("Porsi emas di portofolio (acuan umum)", "5–15%")
        cara = {1: "sekali beli di awal bulan", 2: "dua kali (awal dan pertengahan bulan)", 4: "empat kali (tiap minggu)"}[rec["tahap"]]
        st.markdown(f"**Cara membeli:** {cara}. Semakin tinggi risiko, semakin kecil tiap pembelian agar tidak 'salah waktu' di hari yang ekstrem. "
                    "Aturan: Tenang = 1 kali, Normal = 2 kali, Panik = 4 kali (aturan praktis, bukan hasil optimasi).")
        st.markdown("**Alasan:**")
        for x in rec["alasan"]:
            st.markdown(f"- {x}")
        with st.expander("Mengapa tidak ada pengali 'beli lebih banyak saat murah'?"):
            st.markdown("Aturan klasik ('beli lebih banyak kalau harga jauh di bawah rata-rata 200 hari atau jauh dari puncak') diuji pada data 10 tahun ini. "
                        "Hasilnya tidak mendukung aturan itu:")
            st.dataframe(A.uji_aturan_ma200(df).style.format({"Rata-rata return 63 hari (%)": "{:.2f}", "Median (%)": "{:.2f}", "Hari": "{:.0f}"}), width="stretch")
            st.caption("Harga yang 'mahal' (jauh di atas MA200) justru diikuti return 3 bulan yang tidak lebih buruk, dan turun dari puncak tidak otomatis berarti peluang lebih baik. "
                       "Periode uji didominasi tren naik 2024–2025 dan jendelanya tumpang-tindih, jadi ini bukan bukti kuat, tetapi cukup untuk tidak memakai aturan itu.")
        st.markdown("**Prinsip untuk investor jangka panjang**")
        st.markdown("- Cicil rutin (dollar-cost averaging), jangan menebak puncak/dasar.\n"
                    "- Pakai dana dingin; horizon minimal 3–5 tahun.\n"
                    "- Emas penyeimbang portofolio, bukan satu-satunya aset.\n"
                    "- Siapkan diri untuk rentang gerak 1 bulan seperti di tab Prediktif.")
        st.markdown("##### Simulasi: cicil bulanan vs sekali beli (data historis)")
        thn_s = st.slider("Mulai menabung dari (tahun lalu)", 1, 9, 5)
        dd_ = c[c.index >= c.index.max() - pd.DateOffset(years=thn_s)]
        bulanan = dd_.groupby([dd_.index.year, dd_.index.month]).first()
        oz = (anggaran / bulanan).sum()
        modal_total = anggaran * len(bulanan)
        sekaligus = modal_total / dd_.iloc[0] * dd_.iloc[-1]
        k = st.columns(3)
        k[0].metric("Total modal", f"${modal_total:,.0f}")
        k[1].metric("Nilai sekarang (cicil)", f"${oz * c.iloc[-1]:,.0f}", f"{(oz * c.iloc[-1] / modal_total - 1) * 100:+.1f}%")
        k[2].metric("Nilai sekarang (sekali beli di awal)", f"${sekaligus:,.0f}", f"{(sekaligus / modal_total - 1) * 100:+.1f}%")
        st.caption("Sekali beli di awal hanya unggul jika harga naik terus setelahnya, dan itu baru diketahui belakangan. Cicilan mengurangi risiko salah waktu masuk.")
    else:
        a, b = st.columns(2)
        modal = a.number_input("Modal trading (USD)", 100.0, 10_000_000.0, 10_000.0, 500.0)
        risk = b.slider("Risiko maksimum per transaksi (% modal)", 0.25, 3.0, 1.0, 0.25)
        rec = rekomendasi_trader(df, pk, modal, risk)
        rz = rec["rezim"]
        (st.success if rec["arah"].startswith("BELI") else st.error if rec["arah"].startswith("JUAL") else st.info)(f"**Sinyal tren+RSI: {rec['arah']}**")
        k = st.columns(4)
        k[0].metric("Harga saat ini", f"${rec['harga']:,.0f}")
        k[1].metric("ATR14 (rentang harian)", f"${rec['atr']:,.0f}")
        k[2].metric("RSI14", f"{rec['rsi']:.0f}")
        k[3].metric("Kondisi risiko", rz["nama"], f"vol {rz['rasio']:.1f}× rata-rata", delta_color="off")
        if "stop_loss" in rec:
            k = st.columns(4)
            k[0].metric("Stop-loss (2×ATR)", f"${rec['stop_loss']:,.0f}")
            k[1].metric("Take-profit (3×ATR)", f"${rec['take_profit']:,.0f}", f"R:R {rec['rr']:.1f}")
            k[2].metric("Ukuran posisi", f"{rec['ukuran_oz']:.2f} oz")
            k[3].metric("Risiko jika kena stop", f"${rec['risiko_usd']:,.0f}")
            st.caption("Ukuran posisi = risiko per transaksi ÷ jarak stop (2×ATR), jadi otomatis mengecil saat pasar bergejolak.")
        else:
            st.info("Tidak ada setup yang memenuhi aturan: menunggu lebih baik daripada memaksa transaksi.")
        st.markdown("**Alasan:**")
        for x in rec["alasan"]:
            st.markdown(f"- {x}")
        st.markdown("##### Backtest: tiga cara memegang emas (biaya 0,05% per pergantian posisi)")
        bt = backtest(df)
        fig = go.Figure()
        for col, cl in (("Buy & hold", GREY), ("Posisi mengikuti volatilitas", BLUE), ("Sinyal tren+RSI (long/flat)", GOLD)):
            fig.add_trace(go.Scatter(x=bt["equity"].index, y=bt["equity"][col], name=col, line=dict(color=cl, width=2)))
        fig.update_layout(height=320, margin=dict(t=20, b=10), yaxis_title="Nilai (awal = 1)", legend=dict(orientation="h"))
        st.plotly_chart(fig)
        st.dataframe(bt["stats"].style.format("{:.2f}"), width="stretch")
        s = bt["stats"]
        st.caption(f"Posisi mengikuti volatilitas (mengecil saat pasar bergejolak, maksimal 1×, tanpa leverage) menurunkan drawdown dari {s.loc['Buy & hold', 'Max drawdown (%)']:.0f}% "
                   f"ke {s.loc['Posisi mengikuti volatilitas', 'Max drawdown (%)']:.0f}% dengan Sharpe {s.loc['Posisi mengikuti volatilitas', 'Sharpe (rf=0)']:.2f} vs "
                   f"{s.loc['Buy & hold', 'Sharpe (rf=0)']:.2f}, tetapi return tahunannya sedikit lebih rendah. Sinyal tren+RSI jauh lebih sering di luar pasar: "
                   "risikonya lebih kecil, tetapi return-nya juga jauh lebih kecil dan tidak mengalahkan buy & hold. Periode ini didominasi tren naik emas, "
                   "dan hasil masa lalu tidak menjamin masa depan.")

# ================================================================= KUALITAS DATA
with t5:
    st.subheader("Sumber & kualitas data")
    st.dataframe(pd.DataFrame({"Seri": list(kual["sumber"]), "Sumber diambil dari": list(kual["sumber"].values())}), hide_index=True, width="stretch")
    a, b = st.columns(2)
    with a:
        st.markdown("**Tanggal terakhir tiap seri**")
        st.dataframe(pd.DataFrame({"Tanggal terakhir": kual["terakhir_per_seri"]}).astype(str), width="stretch")
    with b:
        cek = {"Jumlah baris dipakai": kual["baris"], "Periode": f"{kual['awal']} s/d {kual['akhir']}",
               "Baris dibuang (data faktor belum lengkap)": kual["dihapus_karena_na"], "Tanggal duplikat": kual["duplikat_tanggal"],
               "Harga ≤ 0": kual["harga_nonpositif"], "High < Low": kual["high_lt_low"], "Celah tanggal > 5 hari": kual["gap_tanggal_gt5"],
               "Return ekstrem (>5σ)": kual["outlier_return"], "Volume sama dgn hari sebelumnya (basi)": kual["volume_basi"]}
        st.dataframe(pd.DataFrame({"Hasil": {k_: str(v) for k_, v in cek.items()}}), width="stretch")
    st.caption("Catatan metode: tabel dasar memakai faktor FRED yang digeser 1 hari (baru tersedia keesokan harinya) dan CPI dipakai setelah ±45 hari dari bulan rujukannya, "
               "supaya prediksi tidak 'mengintip' masa depan. Untuk analisis diagnostik, faktor digeser balik ke tanggal yang sama dengan emas. "
               "Volume GC=F di Yahoo kadang basi dan tidak dipakai sebagai fitur.")
    with st.expander("Lihat data gabungan"):
        st.dataframe(df.tail(300).round(3), width="stretch")
        st.download_button("Unduh CSV", df.to_csv().encode(), "emas_faktor_gabungan.csv", "text/csv")
