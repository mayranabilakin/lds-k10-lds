"""Analisis deskriptif, diagnostik, dan rezim (Tahap 2-3). Logikanya sama dengan notebook 03 dan 04.

Penting: tabel dari `build_dataset` memakai faktor yang DIGESER 1 hari (aman untuk prediksi).
Untuk diagnostik ("apa yang bergerak bersama emas hari itu?") faktor harus memakai tanggal yang
sama dengan emas, jadi `tanggal_sama` menggeser baliknya.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

FAKTOR3 = ["Dolar", "RealYield", "VIX"]
FAKTOR4 = FAKTOR3 + ["CPI_YoY"]
H = 20                                         # horizon rezim real yield / return ke depan (hari bursa)
BATAS_VIX = [0, 15, 25, np.inf]
NAMA_VIX = ["Rendah", "Sedang", "Tinggi"]
NAMA_RY = ["Turun", "Stabil", "Naik"]


def tanggal_sama(df: pd.DataFrame) -> pd.DataFrame:
    s = df.copy()
    s[FAKTOR3] = df[FAKTOR3].shift(-1)
    return s.dropna(subset=FAKTOR3)


def perubahan(sama: pd.DataFrame, h: int = 1) -> pd.DataFrame:
    """Perubahan emas/dolar/VIX dalam %, real yield dan CPI dalam poin persen."""
    out = pd.DataFrame(index=sama.index)
    out["Emas"] = sama["Close"].pct_change(h, fill_method=None) * 100
    out["Dolar"] = sama["Dolar"].pct_change(h, fill_method=None) * 100
    out["RealYield"] = sama["RealYield"].diff(h)
    out["VIX"] = sama["VIX"].pct_change(h, fill_method=None) * 100
    out["CPI_YoY"] = sama["CPI_YoY"].diff(h)
    return out.dropna()


def statistik_return(r_pct: pd.Series) -> dict:
    r = r_pct.dropna()
    return {
        "rata": float(r.mean()), "std": float(r.std()), "skew": float(stats.skew(r)),
        "kurtosis": float(stats.kurtosis(r)), "jb_p": float(stats.jarque_bera(r).pvalue),
        "var95": float(np.percentile(r, 5)), "var99": float(np.percentile(r, 1)),
        "turun2": int((r < -2).sum()), "naik2": int((r > 2).sum()),
    }


def ringkasan_tahun(c: pd.Series) -> pd.DataFrame:
    r = c.pct_change(fill_method=None)
    mdd = lambda s: (s / s.cummax() - 1).min() * 100
    return pd.DataFrame({
        "Return tahun (%)": c.groupby(c.index.year).apply(lambda s: (s.iloc[-1] / s.iloc[0] - 1) * 100),
        "Volatilitas tahunan (%)": r.groupby(r.index.year).std() * np.sqrt(252) * 100,
        "Max drawdown (%)": c.groupby(c.index.year).apply(mdd),
    })


def korelasi_statis(chg1: pd.DataFrame, chg20: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for nama, chg in (("Harian", chg1), ("20 hari", chg20)):
        for f in FAKTOR4:
            pr, pp = stats.pearsonr(chg["Emas"], chg[f])
            sr, sp = stats.spearmanr(chg["Emas"], chg[f])
            rows.append({"Horizon": nama, "Faktor": f, "Pearson": pr, "p (Pearson)": pp, "Spearman": sr, "p (Spearman)": sp})
    return pd.DataFrame(rows).set_index(["Horizon", "Faktor"])


def korelasi_rolling(chg1: pd.DataFrame, jendela: int = 126) -> pd.DataFrame:
    return pd.DataFrame({f: chg1["Emas"].rolling(jendela).corr(chg1[f]) for f in FAKTOR3}).dropna()


def korelasi_lag(chg1: pd.DataFrame, lags=(0, 1, 2, 5, 10)) -> pd.DataFrame:
    return pd.DataFrame({L: {f: chg1["Emas"].corr(chg1[f].shift(L)) for f in FAKTOR4} for L in lags})


def rezim_vix(sama: pd.DataFrame) -> dict:
    """Rezim volatilitas dari VIX: perilaku emas, uji beda, dan korelasi di dalam tiap rezim."""
    ret = sama["Close"].pct_change(fill_method=None) * 100
    rez = pd.cut(sama["VIX"], BATAS_VIX, labels=NAMA_VIX)

    def ringkas(g):
        return pd.Series({"Hari": len(g), "Rata-rata harian (%)": g.mean(), "Std harian (%)": g.std(),
                          "Volatilitas tahunan (%)": g.std() * np.sqrt(252), "% hari naik": (g > 0).mean() * 100,
                          "Terburuk (%)": g.min(), "Terbaik (%)": g.max()})

    ringkas_tbl = ret.groupby(rez, observed=True).apply(ringkas).unstack().reindex(NAMA_VIX)
    a, b = ret[rez == "Rendah"].dropna(), ret[rez == "Tinggi"].dropna()
    if len(a) >= 10 and len(b) >= 10:                       # rentang tanggal pendek bisa tanpa hari VIX tinggi/rendah
        uji = {"levene_p": float(stats.levene(a, b).pvalue), "mw_p": float(stats.mannwhitneyu(a, b).pvalue),
               "rasio_std": float(b.std() / a.std())}
    else:
        uji = {"levene_p": np.nan, "mw_p": np.nan, "rasio_std": np.nan}

    chg = perubahan(sama, 1)
    rv = rez.reindex(chg.index)
    kor = pd.DataFrame({n: {f: chg.loc[rv == n, "Emas"].corr(chg.loc[rv == n, f]) for f in FAKTOR3} for n in NAMA_VIX}).T
    kor.loc["Seluruh periode"] = [chg["Emas"].corr(chg[f]) for f in FAKTOR3]
    return {"rezim": rez, "ringkas": ringkas_tbl, "uji": uji, "korelasi": kor,
            "hari": rez.value_counts().reindex(NAMA_VIX)}


def _batas_tercile(dRY: pd.Series) -> np.ndarray:
    return dRY.quantile([1 / 3, 2 / 3]).values


def rezim_realyield(df: pd.DataFrame, sama: pd.DataFrame) -> dict:
    """Rezim perubahan real yield 20 hari: emas SELAMA jendela vs 20 hari SETELAH rezim diketahui."""
    batas = _batas_tercile(sama["RealYield"].diff(H))
    cut = lambda s: pd.cut(s, [-np.inf, batas[0], batas[1], np.inf], labels=NAMA_RY)

    def agg(y, rez):
        t = y.groupby(rez, observed=True).agg(["count", "mean", "median", lambda s: (s > 0).mean() * 100])
        t.columns = ["Hari", "Rata-rata (%)", "Median (%)", "% positif"]
        return t.reindex(NAMA_RY)

    selama = agg(sama["Close"].pct_change(H, fill_method=None) * 100, cut(sama["RealYield"].diff(H)))
    fwd = (df["Close"].shift(-H) / df["Close"] - 1) * 100            # faktor df sudah tergeser -> hanya info yang diketahui
    setelah = agg(fwd, cut(df["RealYield"].diff(H)))
    return {"batas": batas, "selama": selama, "setelah": setelah, "rez_tahu": cut(df["RealYield"].diff(H)), "fwd": fwd}


def korelasi_per_tahun(sama: pd.DataFrame) -> pd.DataFrame:
    chg = perubahan(sama, 1)
    t = chg.groupby(chg.index.year).apply(lambda g: pd.Series({
        "Hari": len(g), "r Emas~Dolar": g["Emas"].corr(g["Dolar"]),
        "r Emas~RealYield": g["Emas"].corr(g["RealYield"]), "r Emas~VIX": g["Emas"].corr(g["VIX"])}))
    t["Real yield rata-rata"] = sama["RealYield"].groupby(sama.index.year).mean()
    t["Return emas tahun (%)"] = sama["Close"].groupby(sama.index.year).apply(lambda s: (s.iloc[-1] / s.iloc[0] - 1) * 100)
    return t


def rezim_gabungan(df: pd.DataFrame, ry: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Rata-rata return emas 20 hari ke depan per kombinasi (VIX x arah real yield) + jumlah hari."""
    tab = pd.DataFrame({"vix": pd.cut(df["VIX"], BATAS_VIX, labels=NAMA_VIX), "ry": ry["rez_tahu"], "fwd": ry["fwd"]}).dropna()
    kw = dict(index="vix", columns="ry", values="fwd", observed=True)
    rata = tab.pivot_table(aggfunc="mean", **kw).reindex(index=NAMA_VIX, columns=NAMA_RY)
    n = tab.pivot_table(aggfunc="count", **kw).reindex(index=NAMA_VIX, columns=NAMA_RY)
    return rata, n


def uji_aturan_ma200(df: pd.DataFrame, h: int = 63) -> pd.DataFrame:
    """Apakah 'harga jauh dari MA200 / jauh dari puncak' benar-benar diikuti return berbeda? (dasar saran preskriptif)"""
    c = df["Close"]
    fwd = (c.shift(-h) / c - 1) * 100
    jar = (c / c.rolling(200).mean() - 1) * 100
    dd = (c / c.rolling(252, min_periods=60).max() - 1) * 100
    g1 = pd.cut(jar, [-np.inf, -5, 10, np.inf], labels=["Murah (< -5% dari MA200)", "Wajar (-5% s/d +10%)", "Mahal (> +10%)"])
    g2 = pd.cut(dd, [-np.inf, -10, 0.001], labels=["Turun >10% dari puncak 1 th", "Dekat puncak 1 th"])
    out = []
    for g in (g1, g2):
        t = fwd.groupby(g, observed=True).agg(["count", "mean", "median"])
        t.columns = ["Hari", f"Rata-rata return {h} hari (%)", f"Median (%)"]
        out.append(t)
    return pd.concat(out)
