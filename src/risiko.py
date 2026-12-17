"""Pilar prediktif: uji arah (Ridge, Gradient Boosting), prakiraan volatilitas (EWMA), rentang ketidakpastian.

Logikanya sama dengan notebooks/05_prediktif_pilih_algoritma.ipynb. Semua penilaian memakai walk-forward
(data uji selalu lebih baru dari data latih, dengan celah sebesar horizon).
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

H = 20                 # horizon (hari bursa, ~1 bulan)
LAMBDA = 0.94          # RiskMetrics
MIN_TRAIN, STEP = 750, 21
BASE = "Baseline (rata-rata historis)"
NAIF = "Naif (vol 20 hari terakhir)"
EWMA = "EWMA (lambda 0,94)"
HAR = "Ridge-HAR+VIX"


def _ridge():
    return make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-1, 4, 20)))


def _gboost():
    return HistGradientBoostingRegressor(max_depth=3, learning_rate=0.03, max_iter=150, min_samples_leaf=40, random_state=0)


def ewma_vol(r_pct: pd.Series) -> pd.Series:
    """Volatilitas EWMA dianualkan (%). r_pct = return harian dalam %."""
    return np.sqrt((r_pct ** 2).ewm(alpha=1 - LAMBDA, adjust=False, min_periods=20).mean()) * np.sqrt(252)


def siapkan(df: pd.DataFrame) -> dict:
    c = df["Close"]
    r = c.pct_change(fill_method=None) * 100
    f = pd.DataFrame(index=df.index)
    for k in (5, 20, 60):
        f[f"ret{k}"] = c.pct_change(k, fill_method=None) * 100
        f[f"vol{k}"] = r.rolling(k).std()
    f["jarak_ma200"] = (c / c.rolling(200).mean() - 1) * 100
    f["dolar20"] = df["Dolar"].pct_change(20, fill_method=None) * 100
    f["ry"], f["ry20"] = df["RealYield"], df["RealYield"].diff(20)
    f["vix"], f["vix_d5"] = df["VIX"], df["VIX"].diff(5)
    f["cpi"] = df["CPI_YoY"]

    y_ret = (c.shift(-H) / c - 1) * 100
    y_vol = pd.concat([r.shift(-i) for i in range(1, H + 1)], axis=1).std(axis=1) * np.sqrt(252)
    ew = ewma_vol(r)
    siap = f.notna().all(axis=1) & ew.notna()
    ok = siap & y_ret.notna() & y_vol.notna()
    X = f[ok]
    lipatan = [(s, min(s + STEP, len(X))) for s in range(MIN_TRAIN, len(X), STEP)]
    return {"df": df, "c": c, "r": r, "fitur": f, "ewma": ew, "siap": siap, "X": X, "ya": y_ret[ok], "yb": y_vol[ok],
            "EW": ew[ok], "lipatan": lipatan}


def _walk_forward(P, buat_model, y):
    X, lipatan = P["X"], P["lipatan"]
    pred = pd.Series(np.nan, index=X.index)
    dasar = pred.copy()
    for s, e in lipatan:
        tr = slice(0, s - H)
        m = buat_model().fit(X.iloc[tr], y.iloc[tr])
        pred.iloc[s:e] = m.predict(X.iloc[s:e])
        dasar.iloc[s:e] = y.iloc[tr].mean()
    return pred, dasar


def _rmse(y, p) -> float:
    return float(np.sqrt(((y - p) ** 2).mean()))


def uji_arah(P) -> dict:
    ya = P["ya"]
    hasil, preds, dasar = {}, {}, None
    for nama, mk in (("Ridge", _ridge), ("Gradient Boosting", _gboost)):
        p, b = _walk_forward(P, mk, ya)
        m = p.notna()
        preds[nama], dasar = p, b
        hasil[nama] = {"RMSE": _rmse(ya[m], p[m]),
                       "R2 luar-sampel": 1 - ((ya[m] - p[m]) ** 2).sum() / ((ya[m] - b[m]) ** 2).sum(),
                       "Akurasi arah (%)": (np.sign(p[m]) == np.sign(ya[m])).mean() * 100,
                       "IC Spearman": stats.spearmanr(p[m], ya[m])[0]}
    hasil[BASE] = {"RMSE": _rmse(ya[m], dasar[m]), "R2 luar-sampel": 0.0,
                   "Akurasi arah (%)": (ya[m] > 0).mean() * 100, "IC Spearman": np.nan}
    tabel = pd.DataFrame(hasil).T.reindex(["Ridge", "Gradient Boosting", BASE])
    return {"tabel": tabel, "ada_skill": bool((tabel.loc[["Ridge", "Gradient Boosting"], "R2 luar-sampel"] > 0).any()),
            "pred": preds, "dasar": dasar}


def uji_volatilitas(P) -> dict:
    X, yb, EW, lipatan = P["X"], P["yb"], P["EW"], P["lipatan"]
    naif = X["vol20"] * np.sqrt(252)
    L = pd.DataFrame({"l5": np.log(X["vol5"] * np.sqrt(252)), "l20": np.log(naif),
                      "l60": np.log(X["vol60"] * np.sqrt(252)), "lvix": np.log(X["vix"])})
    har = pd.Series(np.nan, index=X.index)
    rata = har.copy()
    for s, e in lipatan:
        tr = slice(0, s - H)
        m = _ridge().fit(L.iloc[tr], np.log(yb.iloc[tr]))
        har.iloc[s:e] = np.exp(m.predict(L.iloc[s:e]))
        rata.iloc[s:e] = yb.iloc[tr].mean()
    mk = har.notna()
    kand = {"Rata-rata historis": rata, NAIF: naif, EWMA: EW, HAR: har}
    tabel = pd.DataFrame({n: {"RMSE (poin vol %)": _rmse(yb[mk], p[mk]),
                              "Korelasi dg vol sebenarnya": float(np.corrcoef(p[mk], yb[mk])[0, 1])}
                          for n, p in kand.items()}).T
    tabel["Skill vs naif (%)"] = (1 - tabel["RMSE (poin vol %)"] / tabel.loc[NAIF, "RMSE (poin vol %)"]) * 100
    g = pd.DataFrame({"EWMA": (yb - EW) ** 2, "Naif": (yb - naif) ** 2, HAR: (yb - har) ** 2})[mk]
    per_th = np.sqrt(g.groupby(g.index.year).mean())
    per_th["EWMA lebih baik dari naif?"] = per_th["EWMA"] < per_th["Naif"]
    return {"tabel": tabel, "kandidat": kand, "mask": mk, "per_tahun": per_th, "terbaik": tabel["RMSE (poin vol %)"].idxmin(),
            "vix_menambah": bool(tabel.loc[HAR, "RMSE (poin vol %)"] < tabel.loc[EWMA, "RMSE (poin vol %)"])}


def uji_rentang(P) -> dict:
    X, ya, EW, lipatan = P["X"], P["ya"], P["EW"], P["lipatan"]
    skala = EW * np.sqrt(H / 252)
    lo, hi, lo_t, hi_t = (pd.Series(np.nan, index=X.index) for _ in range(4))
    for s, e in lipatan:
        tr = slice(0, s - H)
        z = ya.iloc[tr] / skala.iloc[tr]
        q10, q90 = z.quantile(.10), z.quantile(.90)
        lo.iloc[s:e], hi.iloc[s:e] = q10 * skala.iloc[s:e], q90 * skala.iloc[s:e]
        lo_t.iloc[s:e], hi_t.iloc[s:e] = ya.iloc[tr].quantile(.10), ya.iloc[tr].quantile(.90)
    mm = lo.notna()
    kalib = pd.DataFrame({
        "Rentang adaptif (EWMA)": {"Cakupan aktual (%)": ((ya[mm] >= lo[mm]) & (ya[mm] <= hi[mm])).mean() * 100,
                                   "Lebar rata-rata (poin %)": (hi - lo)[mm].mean()},
        "Rentang tetap (sejarah)": {"Cakupan aktual (%)": ((ya[mm] >= lo_t[mm]) & (ya[mm] <= hi_t[mm])).mean() * 100,
                                    "Lebar rata-rata (poin %)": (hi_t - lo_t)[mm].mean()}}).T
    kalib["Target cakupan (%)"] = 80
    rez = pd.cut(X["vix"][mm], [0, 15, 25, np.inf], labels=["VIX rendah", "VIX sedang", "VIX tinggi"])
    ok_a = (ya[mm] >= lo[mm]) & (ya[mm] <= hi[mm])
    ok_t = (ya[mm] >= lo_t[mm]) & (ya[mm] <= hi_t[mm])
    per_rez = pd.DataFrame({"Cakupan adaptif (%)": ok_a.groupby(rez, observed=True).mean() * 100,
                            "Cakupan tetap (%)": ok_t.groupby(rez, observed=True).mean() * 100,
                            "Lebar adaptif (poin %)": (hi - lo)[mm].groupby(rez, observed=True).mean(),
                            "Lebar tetap (poin %)": (hi_t - lo_t)[mm].groupby(rez, observed=True).mean(),
                            "Hari": rez.value_counts()})
    return {"kalib": kalib, "per_rezim": per_rez, "lo": lo, "hi": hi, "mask": mm}


def prakiraan(P, ada_skill: bool) -> dict:
    """Prakiraan untuk baris terbaru (yang jawabannya belum diketahui)."""
    c, ew, ya, EW = P["c"], P["ewma"], P["ya"], P["EW"]
    terbaru = P["fitur"].index[P["siap"]][-1]
    sigma = float(ew.loc[terbaru])
    z = ya / (EW * np.sqrt(H / 252))
    q = z.quantile([.10, .50, .90])
    sd20 = sigma * np.sqrt(H / 252)
    return {"tanggal_data": terbaru, "harga_terakhir": float(c.loc[terbaru]), "vol_ewma": sigma,
            "vol_rata_historis": float(ew.mean()), "vol_persentil": float((ew.dropna() < sigma).mean() * 100),
            "rentang80": [float(q[.10] * sd20), float(q[.90] * sd20)], "median": float(q[.50] * sd20),
            "peluang_naik": float((ya > 0).mean() * 100), "model_arah_menang": bool(ada_skill)}


def jalankan(df: pd.DataFrame) -> dict:
    """Seluruh pipeline prediktif untuk dashboard (dicache oleh pemanggil)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        P = siapkan(df)
        a, b, r = uji_arah(P), uji_volatilitas(P), uji_rentang(P)
        return {"P": P, "arah": a, "vol": b, "rentang": r, "prakiraan": prakiraan(P, a["ada_skill"])}
