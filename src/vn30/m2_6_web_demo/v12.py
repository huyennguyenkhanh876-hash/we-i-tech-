"""Suy luận ba mô hình đa khung của module [5] (gói deployment nhóm tải lên 13/12/2026).

- H05: BiLSTM, 5 phút      (models/v12/h5,  engine v12)
- H30: PatchTST, 30 phút   (models/v12/h30, engine v12)
- H60: TiDE, 60 phút       (models/v12/h60, engine v11)

Nguyên tắc: KHÔNG train lại, KHÔNG chỉnh tham số. Mỗi khung dùng đúng engine và đúng bundle đi kèm
(`winner_bundle.joblib`), đúng danh sách đặc trưng và đúng bộ chuẩn hóa đã khóa (`locked_selection.json`).
Dự báo chỉ là quyết định thô, không phải lệnh khớp được: trang phải ghi rõ điều đó.

Hai khác biệt so với môi trường của nhóm, đều được xử lý tường minh ở đây:
1. `optuna` chỉ dùng khi train. Web chỉ suy luận nên chặn import (không phải cài thêm gói nặng).
2. Bundle được pickle bằng scikit-learn 1.6.1, ta chạy 1.9.1 nên thuộc tính `_fill_dtype` của SimpleImputer
   đổi tên thành `_fit_dtype`. Chỉ khôi phục đúng dtype đó; phần toán của imputer/scaler không đổi.
3. Bảng tin FiNTA (`cafef_news_finta_master.csv`) không có trong repo, nên các đặc trưng cảm xúc được
   imputer điền bằng trung vị lúc huấn luyện (giá trị hằng). Dự báo vì thế KHÔNG phản ánh tin tức —
   trang phải nói rõ điều này thay vì để người xem hiểu nhầm.
"""
from __future__ import annotations

import importlib.util
import json
import sys
import types
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from vn30.m2_6_web_demo import engine as E

V12 = E.ROOT / "models" / "v12"
HORIZONS = ("h5", "h30", "h60")
MARKET_LABEL = {"spot": "VN30", "futures": "VN30F1M"}


# ------------------------------------------------------------------ nạp engine của nhóm
def _install_optuna_stub() -> None:
    if "optuna" in sys.modules:
        return
    opt = types.ModuleType("optuna")
    opt.create_study = lambda *a, **k: None                                   # chỉ dùng khi train
    opt.samplers = types.SimpleNamespace(RandomSampler=object, TPESampler=object)
    opt.pruners = types.SimpleNamespace(NopPruner=object, MedianPruner=object)
    opt.trial = types.SimpleNamespace(TrialState=types.SimpleNamespace(COMPLETE="complete"))
    sys.modules["optuna"] = opt


@lru_cache(maxsize=None)
def engine_for(horizon: str):
    """Nạp engine đi kèm của một khung (v12 cho h5/h30, v11 cho h60)."""
    _install_optuna_stub()
    meta = meta_of(horizon)
    path = V12 / horizon / meta["engine"]
    spec = importlib.util.spec_from_file_location(f"v12_engine_{horizon}", path)
    if spec is None or spec.loader is None:                                   # pragma: no cover
        raise ImportError(f"Không nạp được engine {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@lru_cache(maxsize=None)
def meta_of(horizon: str) -> dict:
    return json.loads((V12 / horizon / "meta.json").read_text(encoding="utf-8"))


@lru_cache(maxsize=None)
def _bundle(horizon: str) -> dict:
    b = joblib.load(V12 / horizon / "winner_bundle.joblib")
    imp = b.get("imputer")
    if imp is not None and not hasattr(imp, "_fill_dtype"):                   # sklearn 1.6 → 1.9
        imp._fill_dtype = np.asarray(imp.statistics_).dtype
    return b


@lru_cache(maxsize=None)
def _lock(horizon: str) -> dict:
    return json.loads((V12 / horizon / "locked_selection.json").read_text(encoding="utf-8"))


# ------------------------------------------------------------------ dữ liệu và đặc trưng
def _empty_news() -> pd.DataFrame:
    """Khung tin rỗng đúng cột: chưa có bảng FiNTA trong repo (xem docstring đầu tệp)."""
    return pd.DataFrame({"published_at": pd.Series(dtype="datetime64[ns]"),
                         "available_at_model_compatible": pd.Series(dtype="datetime64[ns]"),
                         "finta_sentiment_score": pd.Series(dtype=float),
                         "field": pd.Series(dtype=object)})


def _spot_path() -> Path:
    return E.ROOT / "data" / "live" / "VN30_Spot_5m_live.csv"


def _fut_path() -> Path:
    return E.ROOT / "data" / "live" / "VN30F1M_5m_live.csv"


@lru_cache(maxsize=4)
def _features(horizon: str, version: str, spot_mtime: float, fut_mtime: float):
    """(đặc trưng, nến VN30, nến VN30F1M) — khoá cache theo mtime để nến mới tự làm mới."""
    eng = engine_for(horizon)
    spot = eng.load_ohlcv([_spot_path()], "spot", "bar_start")
    fut = eng.load_ohlcv([_fut_path()], "futures", "bar_start")
    spot["Decision_Time"] = spot["Bar_Start"] + pd.Timedelta(minutes=5)
    spot["TradeDate"] = spot["Bar_Start"].dt.normalize()
    feats, _spec = eng.feature_frame(spot, fut, _empty_news())
    return feats, spot, fut


def _version() -> str:
    """Dấu hiệu thay đổi dữ liệu live (mtime hai tệp)."""
    try:
        return f"{_spot_path().stat().st_mtime_ns}-{_fut_path().stat().st_mtime_ns}"
    except OSError:
        return "missing"


def features(horizon: str):
    return _features(horizon, _version(), _spot_path().stat().st_mtime, _fut_path().stat().st_mtime)


# ------------------------------------------------------------------ dự báo
def forecast(horizon: str) -> dict:
    """Dự báo thô cho nến cuối cùng đã đóng của một khung."""
    eng = engine_for(horizon)
    feats, spot, fut = features(horizon)
    fut_close = float(fut["Close"].iloc[-1])
    anchor = float(spot["Close"].iloc[-1])
    out = eng.infer_latest(_bundle(horizon), _lock(horizon), feats, fut_close, anchor)
    meta = meta_of(horizon)
    minutes = int(horizon[1:])
    dec_ts = pd.Timestamp(spot["Decision_Time"].iloc[-1])
    out.update(model=meta["model_family"], horizon=horizon, minutes=minutes,
               bar_ts=pd.Timestamp(spot["Bar_Start"].iloc[-1]).to_pydatetime(),
               dec_ts=dec_ts.to_pydatetime(),
               target_ts=(dec_ts + pd.Timedelta(minutes=minutes)).to_pydatetime(),
               reference_futures_close=fut_close, anchor_spot_close=anchor,
               evaluation=meta["evaluation"], status=meta["status"], sentiment_filled=True)
    return out


def all_forecasts() -> list[dict]:
    """Dự báo của cả ba khung; khung nào lỗi thì trả về mục có 'error' thay vì làm sập trang."""
    out = []
    for h in HORIZONS:
        try:
            out.append(forecast(h))
        except Exception as exc:                                              # noqa: BLE001 - nguồn ngoài/lệch phiên bản
            out.append({"horizon": h, "minutes": int(h[1:]), "error": f"{type(exc).__name__}: {exc}",
                        "model": meta_of(h).get("model_family", "?")})
    return out


# ------------------------------------------------------------------ bảng số liệu đã khóa
def metrics() -> pd.DataFrame:
    """Bảng đúng hướng / MAE / R² của ba khung, đọc từ models/v12/<khung>/metrics.csv."""
    frames = []
    for path in sorted(V12.glob("h*/metrics.csv")):
        df = pd.read_csv(path, encoding="utf-8-sig")
        df["horizon"] = path.parent.name
        frames.append(df)
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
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
        rows.append({"Khung": f"{m['model_family']} · {m['horizon_minutes']} phút",
                     "Mô hình": m["model_family"], "Lookback": m["lookback"], "Số đặc trưng": m["n_features"],
                     "Trạng thái khóa": m["status"], "Giai đoạn đánh giá": m["evaluation"], "Engine": m["engine"]})
    return pd.DataFrame(rows)
