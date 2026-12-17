"""Fitur, model prediksi return emas, dan evaluasi walk-forward (tanpa kebocoran data)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HORIZONS = {5: "Trader / jangka pendek (5 hari bursa ≈ 1 minggu)",
            63: "Investor jangka panjang (63 hari bursa ≈ 3 bulan)"}


def rsi(close: pd.Series, n: int = 14) -> pd.Series:
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def atr(df: pd.DataFrame, n: int = 14) -> pd.Series:
    pc = df["Close"].shift(1)
    tr = pd.concat([df["High"] - df["Low"], (df["High"] - pc).abs(), (df["Low"] - pc).abs()], axis=1).max(axis=1)
    return tr.rolling(n).mean()


def make_features(df: pd.DataFrame) -> pd.DataFrame:
    """Semua fitur hanya memakai informasi sampai penutupan hari t."""
    c = df["Close"]
    f = pd.DataFrame(index=df.index)
    for k in (1, 5, 20, 60):
        f[f"ret_{k}d"] = c.pct_change(k) * 100
    f["vol_20d"] = c.pct_change().rolling(20).std() * 100
    f["jarak_ma50"] = (c / c.rolling(50).mean() - 1) * 100
    f["jarak_ma200"] = (c / c.rolling(200).mean() - 1) * 100
    f["rsi14"] = rsi(c)
    f["dolar_5d"] = df["Dolar"].pct_change(5) * 100
    f["dolar_20d"] = df["Dolar"].pct_change(20) * 100
    f["realyield_lvl"] = df["RealYield"]
    f["realyield_5d"] = df["RealYield"].diff(5)
    f["realyield_20d"] = df["RealYield"].diff(20)
    f["vix_lvl"] = df["VIX"]
    f["vix_5d"] = df["VIX"].diff(5)
    f["cpi_yoy"] = df["CPI_YoY"]
    return f


def make_target(df: pd.DataFrame, h: int) -> pd.Series:
    """Return maju h hari (%) dari penutupan hari t."""
    return (df["Close"].shift(-h) / df["Close"] - 1) * 100


def _models() -> dict:
    return {
        "Ridge (linear)": make_pipeline(StandardScaler(), Ridge(alpha=50.0)),
        "Random Forest": RandomForestRegressor(n_estimators=200, min_samples_leaf=30, max_features=0.5,
                                               n_jobs=-1, random_state=42),
        "Gradient Boosting": HistGradientBoostingRegressor(max_depth=3, learning_rate=0.03, max_iter=150,
                                                           min_samples_leaf=40, random_state=42),
    }


def _metrics(y: pd.Series, p: pd.Series) -> dict:
    e = y - p
    return {"MAE": float(e.abs().mean()), "RMSE": float(np.sqrt((e ** 2).mean())),
            "Akurasi arah": float((np.sign(y) == np.sign(p)).mean() * 100)}


def run_horizon(df: pd.DataFrame, h: int, n_splits: int = 6) -> dict:
    """Walk-forward (expanding window, gap = h agar target tidak tumpang tindih) + prediksi terbaru."""
    X_all = make_features(df)
    y_all = make_target(df, h)
    ok = X_all.notna().all(axis=1)
    train_idx = ok & y_all.notna()
    X, y = X_all[train_idx], y_all[train_idx]

    oof = pd.DataFrame(index=y.index, dtype=float)
    base = pd.Series(np.nan, index=y.index)
    for tr, te in TimeSeriesSplit(n_splits=n_splits, gap=h).split(X):
        base.iloc[te] = y.iloc[tr].mean()          # baseline: rata-rata return historis
        for name, m in _models().items():
            m.fit(X.iloc[tr], y.iloc[tr])
            oof.loc[X.index[te], name] = m.predict(X.iloc[te])
    mask = base.notna()
    oof, base, yv = oof[mask], base[mask], y[mask]
    # baseline arah "selalu naik" untuk pembanding akurasi arah
    rows = {"Baseline (rata-rata historis)": _metrics(yv, base)}
    rows["Baseline (rata-rata historis)"]["Akurasi arah"] = float((yv > 0).mean() * 100)
    for name in oof.columns:
        rows[name] = _metrics(yv, oof[name])
    metrics = pd.DataFrame(rows).T
    best = metrics.drop(index="Baseline (rata-rata historis)")["RMSE"].idxmin()
    beat_base = metrics.loc[best, "RMSE"] < metrics.loc["Baseline (rata-rata historis)", "RMSE"]

    # model final dilatih pada semua data berlabel, prediksi untuk baris terbaru
    final = _models()[best].fit(X, y)
    x_last = X_all[ok].iloc[[-1]]
    pred = float(final.predict(x_last)[0])
    resid = (yv - oof[best])
    lo, hi = float(pred + resid.quantile(0.10)), float(pred + resid.quantile(0.90))

    imp = None
    if hasattr(final, "feature_importances_"):
        imp = pd.Series(final.feature_importances_, index=X.columns).sort_values(ascending=False)
    elif best.startswith("Ridge"):
        imp = pd.Series(final[-1].coef_, index=X.columns).abs().sort_values(ascending=False)

    return {
        "h": h, "best": best, "metrics": metrics, "beat_baseline": bool(beat_base),
        "pred_ret": pred, "pred_lo": lo, "pred_hi": hi,
        "last_date": x_last.index[0], "last_close": float(df.loc[x_last.index[0], "Close"]),
        "oof": pd.DataFrame({"aktual": yv, "prediksi": oof[best]}),
        "importance": imp, "n_train": int(len(X)),
        "features_last": x_last.iloc[0],
    }
