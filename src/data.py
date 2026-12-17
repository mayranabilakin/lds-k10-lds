"""Pengambilan data otomatis (Yahoo Finance + FRED) dan penggabungan per tanggal.

Alur: unduh langsung -> kalau gagal pakai cache terakhir -> kalau tidak ada pakai data/sampel.
Tanpa API key. Setiap kali dipanggil, data terbaru sampai hari ini ikut terambil.
"""
from __future__ import annotations

import io
import urllib.request
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SAMPEL = ROOT / "data" / "sampel"
CACHE = ROOT / "data" / "cache"
START = "2016-01-01"
CPI_START = "2015-01-01"   # CPI YoY butuh 12 bulan ke belakang, jadi diunduh lebih awal agar data 2016 tidak terbuang

GOLD_TICKER = "GC=F"
FRED = {  # kode FRED -> nama kolom
    "DTWEXBGS": "Dolar",       # Broad trade-weighted USD index (bukan DXY)
    "DFII10": "RealYield",     # 10Y TIPS real yield (%)
    "VIXCLS": "VIX",           # CBOE Volatility Index
    "CPIAUCSL": "CPI",         # bulanan
}
CPI_RELEASE_LAG_DAYS = 45      # CPI bulan m baru terbit sekitar pertengahan bulan m+1
FRED_PUBLISH_LAG_DAYS = 1      # nilai FRED hari t baru tersedia hari t+1 -> dipakai konservatif


def _read_fred(code: str, awal: str = START) -> tuple[pd.Series, str]:
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={code}&cosd={awal}"
    cache = CACHE / f"{code}.csv"
    try:
        with urllib.request.urlopen(url, timeout=20) as r:
            raw = r.read().decode()
        df = pd.read_csv(io.StringIO(raw))
        CACHE.mkdir(parents=True, exist_ok=True)
        cache.write_text(raw)
        src = "FRED (langsung)"
    except Exception:
        if cache.exists():
            df, src = pd.read_csv(cache), "cache lokal"
        else:
            df, src = pd.read_csv(SAMPEL / f"{code}.csv"), "data/sampel"
    df.columns = ["date", code]
    s = pd.to_numeric(df[code], errors="coerce")
    s.index = pd.to_datetime(df["date"])
    return s.rename(code), src


def _read_gold() -> tuple[pd.DataFrame, str]:
    cache = CACHE / "gold.csv"
    try:
        import yfinance as yf

        raw = yf.download(GOLD_TICKER, start=START, auto_adjust=False, progress=False, actions=False)
        if raw.empty:
            raise ValueError("kosong")
        if isinstance(raw.columns, pd.MultiIndex):
            raw.columns = raw.columns.get_level_values(0)
        df, src = raw[["Open", "High", "Low", "Close", "Volume"]].copy(), "Yahoo Finance (langsung)"
        CACHE.mkdir(parents=True, exist_ok=True)
        df.to_csv(cache)
    except Exception:
        if cache.exists():
            df, src = pd.read_csv(cache, index_col=0), "cache lokal"
        else:
            df = pd.read_csv(next(SAMPEL.glob("gold_price_analysis*.csv")), index_col=0)
            src = "data/sampel"
    df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
    df = df[~df.index.duplicated(keep="last")].sort_index()
    return df[["Open", "High", "Low", "Close", "Volume"]].apply(pd.to_numeric, errors="coerce"), src


def load_raw() -> dict:
    gold, gsrc = _read_gold()
    fred, sources = {}, {"Emas (GC=F)": gsrc}
    for code, name in FRED.items():
        fred[code], sources[f"{name} ({code})"] = _read_fred(code, CPI_START if code == "CPIAUCSL" else START)
    return {"gold": gold, "fred": fred, "sources": sources}


def build_dataset(raw: dict) -> tuple[pd.DataFrame, dict]:
    """Gabungkan semua seri ke kalender perdagangan emas. Kembalikan (df, laporan_kualitas)."""
    gold = raw["gold"].dropna(subset=["Close"])
    idx = gold.index
    df = gold.copy()
    q: dict = {"sumber": raw["sources"], "missing_sebelum_isi": {}, "terakhir_per_seri": {}}

    for code, name in FRED.items():
        s = raw["fred"][code].dropna()
        q["terakhir_per_seri"][name] = s.index.max().date()
        if code == "CPIAUCSL":
            m = s.asfreq("MS")
            yoy = m.pct_change(12, fill_method=None) * 100
            yoy.index = yoy.index + pd.Timedelta(days=CPI_RELEASE_LAG_DAYS)
            daily = yoy.dropna().reindex(idx.union(yoy.index)).ffill().reindex(idx)
            df["CPI_YoY"] = daily
            q["missing_sebelum_isi"]["CPI_YoY"] = int(df["CPI_YoY"].isna().sum())
        else:
            aligned = s.reindex(idx)
            q["missing_sebelum_isi"][name] = int(aligned.isna().sum())
            # isi hari tanpa data (libur) maksimal 5 hari, lalu geser agar tidak melihat masa depan
            filled = s.reindex(idx.union(s.index)).ffill(limit=5).reindex(idx)
            df[name] = filled.shift(FRED_PUBLISH_LAG_DAYS)

    q["terakhir_per_seri"]["Emas"] = idx.max().date()
    df = df.dropna(subset=["Dolar", "RealYield", "VIX", "CPI_YoY"])

    # ---- cek kualitas ----
    ret = df["Close"].pct_change()
    z = (ret - ret.mean()) / ret.std()
    gaps = idx.to_series().diff().dt.days
    vol = df["Volume"]
    q.update(
        baris=len(df),
        awal=df.index.min().date(),
        akhir=df.index.max().date(),
        dihapus_karena_na=len(idx) - len(df),
        outlier_return=int((z.abs() > 5).sum()),
        gap_tanggal_gt5=int((gaps > 5).sum()),
        harga_nonpositif=int((df[["Open", "High", "Low", "Close"]] <= 0).any(axis=1).sum()),
        high_lt_low=int((df["High"] < df["Low"]).sum()),
        volume_basi=int(((vol == vol.shift(1)) & vol.notna()).sum()),
        duplikat_tanggal=int(idx.duplicated().sum()),
        usia_data_hari=(date.today() - idx.max().date()).days,
    )
    return df, q
