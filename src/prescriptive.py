"""Aturan keputusan (preskriptif) per profil + backtest. Bukan nasihat investasi.

Dasar aturan (dari Tahap 2-3 dan notebook prediktif):
- Arah harga emas tidak dapat diprediksi andal -> tidak ada saran "beli/jual" yang bersandar pada prediksi arah,
  dan tidak ada pengali cicilan berbasis "murah/mahal" (tidak terbukti, lihat analisis.uji_aturan_ma200).
- Risiko (volatilitas) dapat diprakirakan (EWMA) -> dipakai untuk cara membeli (bertahap) dan ukuran posisi.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .modeling import atr, rsi
from .risiko import ewma_vol


def rezim_risiko(vix: float, pk: dict) -> dict:
    """Kondisi risiko saat ini = yang LEBIH TINGGI dari (a) rezim VIX (batas 15/25, sama dengan Tahap 3) dan
    (b) volatilitas emas sendiri dibanding rata-rata historisnya (batas praktis 0,8x dan 1,5x)."""
    rasio = pk["vol_ewma"] / pk["vol_rata_historis"]
    tingkat_vix = 0 if vix < 15 else 1 if vix <= 25 else 2
    tingkat_emas = 0 if rasio < 0.8 else 1 if rasio < 1.5 else 2
    t = max(tingkat_vix, tingkat_emas)
    nama, tahap = [("Tenang", 1), ("Normal", 2), ("Panik", 4)][t]
    sumber = "VIX" if tingkat_vix > tingkat_emas else "volatilitas emas" if tingkat_emas > tingkat_vix else "VIX dan volatilitas emas"
    return {"nama": nama, "tahap": tahap, "vix": vix, "vol": pk["vol_ewma"], "vol_rata": pk["vol_rata_historis"],
            "rasio": rasio, "persentil": pk["vol_persentil"], "sumber": sumber}


def rekomendasi_jangka_panjang(df: pd.DataFrame, pk: dict, anggaran_bulanan: float) -> dict:
    c = df["Close"]
    rz = rezim_risiko(float(df["VIX"].iloc[-1]), pk)
    lo, hi = pk["rentang80"]
    jarak = (c.iloc[-1] / c.rolling(200).mean().iloc[-1] - 1) * 100
    dd = (c.iloc[-1] / c.rolling(252, min_periods=60).max().iloc[-1] - 1) * 100
    ry20 = float(df["RealYield"].diff(20).iloc[-1])

    alasan = [
        "Arah harga emas tidak dapat diprediksi andal (model Ridge & Gradient Boosting kalah dari tebakan rata-rata pada uji walk-forward), "
        "jadi tidak ada alasan menunda atau menambah cicilan karena 'menebak' arah.",
        f"Kondisi risiko **{rz['nama']}**: VIX {rz['vix']:.0f}, volatilitas {rz['vol']:.0f}% per tahun "
        f"({rz['rasio']:.1f}× rata-rata historis {rz['vol_rata']:.0f}%).",
        f"Dalam 1 bulan ke depan, harga bisa bergerak sekitar {lo:+.1f}% s/d {hi:+.1f}% (rentang 80%); siapkan mental dan dana untuk rentang ini.",
        f"Harga {jarak:+.1f}% dari rata-rata 200 hari dan {dd:.1f}% dari puncak 1 tahun: tidak dipakai sebagai pemicu, "
        "karena di data 10 tahun kondisi 'murah/mahal' ini tidak terbukti diikuti return yang berbeda.",
    ]
    if abs(ry20) > 0.1:
        alasan.append(f"Real yield {'naik' if ry20 > 0 else 'turun'} {abs(ry20):.2f} poin dalam 20 hari. Biasanya emas bergerak berlawanan "
                      "selama periode itu, tetapi 20 hari sesudahnya tidak terbukti lebih buruk/baik, jadi tidak mengubah saran.")
    n = rz["tahap"]
    return {"aksi": "LANJUTKAN CICILAN RUTIN", "jumlah": anggaran_bulanan, "tahap": n, "per_tahap": anggaran_bulanan / n,
            "rezim": rz, "alasan": alasan, "jarak_ma200": jarak, "drawdown": dd, "rentang80": (lo, hi),
            "porsi_portofolio": "5–15% dari portofolio (acuan umum; sesuaikan profil risiko Anda)"}


def sinyal_tren(df: pd.DataFrame) -> pd.Series:
    """+1 long, -1 hindari, 0 tunggu. Hanya tren (MA20/MA50) dan RSI; tanpa prediksi arah (tidak terbukti andal)."""
    c = df["Close"]
    ma20, ma50, r = c.rolling(20).mean(), c.rolling(50).mean(), rsi(c)
    long_ok = (c > ma20) & (c > ma50) & (r < 75)
    short_ok = (c < ma20) & (c < ma50) & (r > 25)
    return pd.Series(np.where(long_ok, 1, np.where(short_ok, -1, 0)), index=df.index)


def rekomendasi_trader(df: pd.DataFrame, pk: dict, modal: float, risiko_pct: float) -> dict:
    c = df["Close"]
    last = float(c.iloc[-1])
    a = float(atr(df).iloc[-1])
    ma20, ma50 = c.rolling(20).mean().iloc[-1], c.rolling(50).mean().iloc[-1]
    r = float(rsi(c).iloc[-1])
    rz = rezim_risiko(float(df["VIX"].iloc[-1]), pk)
    lo, hi = pk["rentang80"]
    d = int(sinyal_tren(df).iloc[-1])
    arah = {1: "BELI (long)", -1: "JUAL / HINDARI (bias turun)", 0: "TAHAN / TUNGGU"}[d]
    alasan = [
        f"Harga {'di atas' if last > ma20 else 'di bawah'} MA20 dan {'di atas' if last > ma50 else 'di bawah'} MA50.",
        f"RSI14 = {r:.0f} ({'jenuh beli' if r > 70 else 'jenuh jual' if r < 30 else 'netral'}).",
        "Sinyal ini hanya dari tren dan RSI. Prediksi arah tidak dipakai karena tidak mengalahkan tebakan rata-rata pada uji walk-forward.",
        f"Kondisi risiko **{rz['nama']}** (VIX {rz['vix']:.0f}); volatilitas {rz['vol']:.0f}% = {rz['rasio']:.1f}× rata-rata. "
        f"Rentang 80% return 1 bulan: {lo:+.1f}% s/d {hi:+.1f}%.",
    ]
    if rz["nama"] == "Panik":
        alasan.append("Pasar sedang panik: pergerakan harian jauh lebih besar dan lebih sulit ditebak. Pertimbangkan menurunkan risiko per transaksi.")
    sl, tp = 2 * a, 3 * a
    out = {"arah": arah, "alasan": alasan, "atr": a, "rsi": r, "harga": last, "rezim": rz, "rentang80": (lo, hi)}
    if d != 0:
        out.update(entry=last, stop_loss=last - d * sl, take_profit=last + d * tp,
                   ukuran_oz=(modal * risiko_pct / 100) / sl, risiko_usd=modal * risiko_pct / 100, rr=tp / sl)
    return out


def backtest(df: pd.DataFrame, biaya_pct: float = 0.05) -> dict:
    """Bandingkan tiga cara memegang emas pada data historis (posisi hari t -> return hari t+1, biaya per pergantian posisi):
    buy & hold; posisi yang mengecil saat volatilitas tinggi (bobot = rata-rata vol masa lalu / vol EWMA, maks 1x, tanpa leverage);
    dan sinyal tren+RSI (long/flat). Tidak ada parameter yang dilatih, jadi tidak perlu walk-forward."""
    c = df["Close"]
    r = c.pct_change(fill_method=None)
    ew = ewma_vol(r * 100)
    target = ew.expanding(min_periods=60).mean()            # hanya data masa lalu
    w_vol = (target / ew).clip(0, 1)
    long_only = (sinyal_tren(df) == 1).astype(float)
    valid = w_vol.notna() & c.rolling(50).mean().notna()
    pos = pd.DataFrame({"Buy & hold": 1.0, "Posisi mengikuti volatilitas": w_vol, "Sinyal tren+RSI (long/flat)": long_only})[valid]
    nxt = r.shift(-1)[valid]
    rets = pd.DataFrame({k: pos[k] * nxt - pos[k].diff().abs().fillna(0) * biaya_pct / 100 for k in pos}).dropna()

    def _s(x):
        ann = (1 + x).prod() ** (252 / len(x)) - 1
        vol = x.std() * np.sqrt(252)
        eq = (1 + x).cumprod()
        return {"Return tahunan (%)": ann * 100, "Volatilitas (%)": vol * 100, "Sharpe (rf=0)": ann / vol if vol else np.nan,
                "Max drawdown (%)": (eq / eq.cummax() - 1).min() * 100}

    stats = pd.DataFrame({k: _s(rets[k]) for k in rets}).T
    stats["Waktu di pasar (%)"] = [pos[k].loc[rets.index].mean() * 100 for k in rets]
    return {"equity": (1 + rets).cumprod(), "stats": stats}
