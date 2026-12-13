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
3. Bảng tin: master gốc của nhóm (359 MB) được tách thành `data/processed/cafef_news_finta_slim.csv`
   (6 cột, 11.856 bài, 20/12/2022–04/12/2026 — đúng tập engine cần). Thiếu tệp thì đặc trưng cảm xúc
   nhận trung vị lúc huấn luyện và giao diện phải nói rõ là chưa dùng tin.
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

V12 = E.ROOT / "models" / "v12"
HORIZONS = ("h5", "h30", "h60")
MARKET_LABEL = {"spot": "VN30", "futures": "VN30F1M"}


# ------------------------------------------------------------------ nạp engine của nhóm
def _stub(name: str, **attrs):
    """Cài module giả nếu môi trường không có (giữ nguyên module thật nếu có)."""
    mod = sys.modules.get(name)
    if mod is not None:
        return mod
    mod = types.ModuleType(name)
    for key, value in attrs.items():
        setattr(mod, key, value)
    sys.modules[name] = mod
    return mod


def _install_stubs() -> None:
    """Engine của nhóm import hai gói chỉ dùng khi train / trong notebook.

    - `optuna`: dùng cho Optuna study lúc huấn luyện; web chỉ suy luận.
    - `IPython.display`: dùng để in bảng trong notebook; web không cần, và Streamlit Cloud không có IPython.
      Thiếu stub này thì `import` engine sẽ nổ ModuleNotFoundError ngay khi mở trang.
    """
    _stub("optuna", create_study=lambda *a, **k: None,
          samplers=types.SimpleNamespace(RandomSampler=object, TPESampler=object),
          pruners=types.SimpleNamespace(NopPruner=object, MedianPruner=object),
          trial=types.SimpleNamespace(TrialState=types.SimpleNamespace(COMPLETE="complete")))
    _stub("IPython", __path__=[])
    _stub("IPython.display", display=lambda *a, **k: None, HTML=lambda *a, **k: None)


@lru_cache(maxsize=None)
def engine_for(horizon: str):
    """Nạp engine đi kèm của một khung (v12 cho h5/h30, v11 cho h60)."""
    _install_stubs()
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
NEWS_FILE = E.ROOT / "data" / "processed" / "cafef_news_finta_slim.csv"


def _empty_news() -> pd.DataFrame:
    return pd.DataFrame({"published_at": pd.Series(dtype="datetime64[ns]"),
                         "available_at_model_compatible": pd.Series(dtype="datetime64[ns]"),
                         "finta_sentiment_score": pd.Series(dtype=float),
                         "field": pd.Series(dtype=object)})


@lru_cache(maxsize=2)
def _news(path: str, mtime: float) -> pd.DataFrame:
    """Bảng tin FiNTA (5 cột cần dùng), tách từ master của nhóm ở thư mục [3.3.3].

    Master gốc 359 MB không đưa vào repo được; tệp này giữ đúng các cột engine cần, từ 20/12/2022
    (đủ cho cửa sổ tin 8 giờ trước mốc bắt đầu dữ liệu 03/01/2023) tới bài mới nhất 04/12/2026.
    Không có tệp thì trả khung rỗng — đặc trưng cảm xúc sẽ nhận trung vị lúc huấn luyện.
    """
    if not path:
        return _empty_news()
    try:
        df = pd.read_csv(path, encoding="utf-8")
    except (FileNotFoundError, pd.errors.ParserError, UnicodeDecodeError):
        return _empty_news()
    for col in ("published_at", "available_at_model_compatible"):
        df[col] = pd.to_datetime(df[col], errors="coerce")
    df["finta_sentiment_score"] = pd.to_numeric(df["finta_sentiment_score"], errors="coerce")
    df["field"] = df["field"].astype(str).str.strip().str.lower()
    return df.dropna(subset=["available_at_model_compatible", "finta_sentiment_score"]).reset_index(drop=True)


def news_frame() -> pd.DataFrame:
    """Bảng tin đang dùng (rỗng nếu chưa có tệp)."""
    try:
        return _news(str(NEWS_FILE), NEWS_FILE.stat().st_mtime)
    except OSError:
        return _empty_news()


def news_stats() -> dict:
    """Thông tin để giao diện nói rõ tin đang được dùng hay không."""
    df = news_frame()
    if df.empty:
        return {"n": 0, "from": None, "to": None}
    return {"n": len(df), "from": df["published_at"].min(), "to": df["published_at"].max()}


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
    feats, _spec = eng.feature_frame(spot, fut, news_frame())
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
               evaluation=meta["evaluation"], status=meta["status"],
               sentiment_covered=_has_news_for(dec_ts))
    return out


def _has_news_for(ts) -> bool:
    """Nến này có tin trước thời điểm quyết định không (bảng tin dừng 04/12/2026)."""
    try:
        st = news_stats()
        return bool(st["n"]) and pd.Timestamp(ts) <= pd.Timestamp(st["to"]) + pd.Timedelta(days=1)
    except Exception:                                     # noqa: BLE001
        return False


def all_forecasts() -> list[dict]:
    """Dự báo của cả ba khung; khung nào lỗi thì trả về mục có 'error' thay vì làm sập trang."""
    out = []
    for h in HORIZONS:
        try:
            out.append(forecast(h))
        except Exception as exc:                                              # noqa: BLE001 - nguồn ngoài/lệch phiên bản
            traceback.print_exc()                                             # ghi log máy chủ để chẩn đoán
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
