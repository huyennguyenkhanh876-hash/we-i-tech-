"""Suy luận bộ ba mô hình dự báo đa khung thống nhất (5m / 30m / 60m).

- 5m:  BiLSTM   (5 phút,  28 đặc trưng giá & phái sinh, lookback 96)
- 30m: PatchTST (30 phút, 12 đặc trưng giá & phái sinh, lookback 12)
- 60m: TiDE     (60 phút, 12 đặc trưng giá & phái sinh, lookback 12)

Cả ba khung dùng chung MỘT engine thống nhất (`models/forecast/vn30_forecast_engine.py`),
hoàn toàn dựa trên dữ liệu giá VN30 + VN30F1M (price-only, không phụ thuộc tin tức live).
Nguyên tắc: KHÔNG train lại, KHÔNG chỉnh tham số — nạp trực tiếp gói mô hình đã khóa.
"""
from __future__ import annotations

import importlib.util
import json
import sys
import traceback
import types
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from vn30.m2_6_web_demo import engine as E

FORECAST_DIR = E.ROOT / "models" / "forecast"
HORIZONS = ("5m", "30m", "60m")
MARKET_LABEL = {"spot": "VN30", "futures": "VN30F1M"}


def _stub(name: str, **attrs):
    mod = sys.modules.get(name)
    if mod is not None:
        return mod
    mod = types.ModuleType(name)
    for key, value in attrs.items():
        setattr(mod, key, value)
    sys.modules[name] = mod
    return mod


def _install_stubs() -> None:
    """Chặn hai thư viện chỉ dùng lúc train/notebook để Streamlit Cloud không báo thiếu gói."""
    _stub(
        "optuna",
        create_study=lambda *a, **k: None,
        samplers=types.SimpleNamespace(RandomSampler=object, TPESampler=object),
        pruners=types.SimpleNamespace(NopPruner=object, MedianPruner=object),
        trial=types.SimpleNamespace(TrialState=types.SimpleNamespace(COMPLETE="complete")),
    )
    _stub("IPython", __path__=[])
    _stub("IPython.display", display=lambda *a, **k: None, HTML=lambda *a, **k: None)


@lru_cache(maxsize=1)
def load_engine():
    """Nạp engine dự báo thống nhất dùng chung cho cả ba khung 5m / 30m / 60m."""
    _install_stubs()
    path = FORECAST_DIR / "vn30_forecast_engine.py"
    spec = importlib.util.spec_from_file_location("vn30_forecast_engine", path)
    if spec is None or spec.loader is None:  # pragma: no cover
        raise ImportError(f"Không nạp được engine {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def engine_for(_horizon: str | None = None):
    return load_engine()


@lru_cache(maxsize=None)
def meta_of(horizon: str) -> dict:
    return json.loads((FORECAST_DIR / horizon / "meta.json").read_text(encoding="utf-8"))


@lru_cache(maxsize=None)
def _bundle(horizon: str) -> dict:
    b = joblib.load(FORECAST_DIR / horizon / "model.joblib")
    imp = b.get("imputer")
    if imp is not None and not hasattr(imp, "_fill_dtype"):  # sklearn 1.6 -> 1.9+
        imp._fill_dtype = np.asarray(imp.statistics_).dtype
    return b


@lru_cache(maxsize=None)
def _config(horizon: str) -> dict:
    return json.loads((FORECAST_DIR / horizon / "config.json").read_text(encoding="utf-8"))


def _spot_path() -> Path:
    return E.ROOT / "data" / "live" / "VN30_Spot_5m_live.csv"


def _fut_path() -> Path:
    return E.ROOT / "data" / "live" / "VN30F1M_5m_live.csv"


@lru_cache(maxsize=2)
def _features_cached(version: str, spot_mtime: float, fut_mtime: float):
    """(ma trận đặc trưng price-only, nến VN30, nến VN30F1M) — dùng chung cho cả 3 khung."""
    eng = load_engine()
    spot = eng.load_ohlcv([_spot_path()], "spot", "bar_start")
    fut = eng.load_ohlcv([_fut_path()], "futures", "bar_start")
    spot["Decision_Time"] = spot["Bar_Start"] + pd.Timedelta(minutes=5)
    spot["TradeDate"] = spot["Bar_Start"].dt.normalize()
    feats, _spec = eng.price_features(spot, fut)
    return feats, spot, fut


def _version() -> str:
    try:
        return f"{_spot_path().stat().st_mtime_ns}-{_fut_path().stat().st_mtime_ns}"
    except OSError:
        return "missing"


def features(_horizon: str | None = None):
    return _features_cached(_version(), _spot_path().stat().st_mtime, _fut_path().stat().st_mtime)


def forecast(horizon: str) -> dict:
    """Dự báo thô cho nến 5 phút cuối cùng đã đóng của một khung (5m / 30m / 60m)."""
    eng = load_engine()
    feats, spot, fut = features(horizon)
    b = _bundle(horizon)
    cfg = _config(horizon)
    meta = meta_of(horizon)

    pred = eng.predict_raw(b, feats, [len(feats) - 1])[0]
    spot_lr = float(pred[0])
    fut_lr = float(pred[1])
    anchor = float(spot["Close"].iloc[-1])
    fut_close = float(fut["Close"].iloc[-1])
    spot_fc = float(anchor * np.exp(spot_lr))
    fut_fc = float(fut_close * np.exp(fut_lr))
    expected_pts = float(fut_close * np.expm1(fut_lr))

    cost_pts = (
        (2 * eng.FEE_PER_SIDE + eng.PIT_RATE * eng.VSDC_IM * fut_close * eng.MULTIPLIER) / eng.MULTIPLIER
        + 2 * eng.SLIPPAGE_TICKS * eng.TICK
    )
    pol = cfg["policy"]
    resid = float(cfg["resid_bps"])
    buy_hurdle = float(cost_pts + (pol.get("kb", 0.0) * resid + pol.get("bb", 0.0)) * fut_close / 1e4)
    sell_hurdle = float(cost_pts + (pol.get("ks", 0.0) * resid + pol.get("bs", 0.0)) * fut_close / 1e4)

    sig = "HOLD"
    if pol.get("kind") != "flat":
        if expected_pts > buy_hurdle and (pol.get("kind") != "agreement" or spot_lr > 0):
            sig = "BUY"
        elif expected_pts < -sell_hurdle and (pol.get("kind") != "agreement" or spot_lr < 0):
            sig = "SELL"

    minutes = int(meta["horizon_minutes"])
    dec_ts = pd.Timestamp(spot["Decision_Time"].iloc[-1])
    return {
        "horizon": horizon,
        "minutes": minutes,
        "model": meta["model_family"],
        "signal": sig,
        "spot_log_return": spot_lr,
        "futures_log_return": fut_lr,
        "spot_forecast": spot_fc,
        "futures_forecast": fut_fc,
        "expected_points": expected_pts,
        "buy_hurdle": buy_hurdle,
        "sell_hurdle": sell_hurdle,
        "bar_ts": pd.Timestamp(spot["Bar_Start"].iloc[-1]).to_pydatetime(),
        "dec_ts": dec_ts.to_pydatetime(),
        "target_ts": (dec_ts + pd.Timedelta(minutes=minutes)).to_pydatetime(),
        "reference_futures_close": fut_close,
        "anchor_spot_close": anchor,
        "evaluation": meta["evaluation"],
        "status": meta["status"],
        "policy": pol.get("name", "cost_0"),
        "feature_set": meta.get("feature_set", "price_only"),
    }


def all_forecasts() -> list[dict]:
    """Dự báo cho cả ba khung 5m / 30m / 60m."""
    out = []
    for h in HORIZONS:
        try:
            out.append(forecast(h))
        except Exception as exc:  # noqa: BLE001
            traceback.print_exc()
            m = meta_of(h) if (FORECAST_DIR / h / "meta.json").exists() else {}
            out.append(
                {
                    "horizon": h,
                    "minutes": int(m.get("horizon_minutes", h.rstrip("m"))),
                    "error": f"{type(exc).__name__}: {exc}",
                    "model": m.get("model_family", "?"),
                }
            )
    return out


def metrics() -> pd.DataFrame:
    """Bảng chỉ số MAE / RMSE / R² / đúng hướng của ba khung, đọc từ models/forecast/<khung>/metrics.csv."""
    frames = []
    for h in HORIZONS:
        path = FORECAST_DIR / h / "metrics.csv"
        if path.exists():
            df = pd.read_csv(path, encoding="utf-8-sig")
            df["horizon"] = h
            frames.append(df)
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True).sort_values(["horizon_minutes", "market"]).reset_index(drop=True)
    df["Khung"] = df["model"] + " · " + df["horizon_minutes"].astype(int).astype(str) + " phút"
    df["Thị trường"] = df["market"].map(MARKET_LABEL).fillna(df["market"])
    return df


def meta_table() -> pd.DataFrame:
    rows = []
    for h in HORIZONS:
        try:
            m = meta_of(h)
        except FileNotFoundError:
            continue
        rows.append(
            {
                "Khung": f"{m['model_family']} · {m['horizon_minutes']} phút",
                "Mô hình": m["model_family"],
                "Đặc trưng": f"{m['n_features']} (giá & phái sinh)",
                "Lookback": m["lookback"],
                "Trạng thái cổng": m["status"],
                "Giai đoạn đánh giá": m["evaluation"],
                "Engine": m["engine"],
            }
        )
    return pd.DataFrame(rows)
