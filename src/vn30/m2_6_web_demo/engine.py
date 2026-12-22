"""Phần tính toán của Web Demo (không phụ thuộc Streamlit, test được bằng pytest).

Mọi bước dùng lại đúng code của bước 5, không viết lại logic:
- dữ liệu: data/live/ (= data/processed/*_ext.csv + nến mới từ DNSE), đọc bằng load_prices / load_futures;
- đặc trưng: build_features với đúng nhóm của bước 5, lấy cột theo thứ tự trong bundle.json;
- dự báo: các mạng BiLSTM trong models/m2_5_bilstm_vn30_5m/ (trung bình 5 seed), cửa sổ không vượt qua ngày;
- tín hiệu, bảng khớp lệnh, backtest, chuẩn so sánh: vn30.m2_5_giao_dich.strategy.

Mốc thời gian: Test của bước 5 là 01/06–04/12/2026. Nến sau 04/12/2026 chỉ để hiển thị (ngoài giai đoạn kiểm định).
"""
from __future__ import annotations

import copy
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from vn30.config import load_config
from vn30.m2_2_du_lieu.data import load_prices
from vn30.m2_2_du_lieu.features import build_features
from vn30.m2_2_du_lieu.features.futures import load_futures
from vn30.m2_2_du_lieu.live import live_config
from vn30.m2_5_giao_dich.bundle import load_bundle
from vn30.m2_5_giao_dich.strategy import (backtest, benchmark_signals, execution_table, make_signals,
                                          roundtrip_cost_bps)

ROOT = Path(__file__).resolve().parents[3]
CONFIG = ROOT / "configs" / "5_giao_dich_f1m.yaml"
BUNDLE = ROOT / "models" / "m2_5_bilstm_vn30_5m"
RUN = ROOT / "results" / "5_giao_dich_f1m" / "run_a819f54161"
RUN_5B = ROOT / "results" / "5b_giao_dich_f1m_lookback200" / "run_17aca794dc"
PAPER_NUMBERS = ROOT / "reports" / "figures" / "paper_numbers.json"
ABLATION_MD = ROOT / "reports" / "ket_qua" / "tong_hop_ablation.md"

TEST_START = pd.Timestamp("2026-06-01")
TEST_END = pd.Timestamp("2026-12-05")          # ngày đầu tiên KHÔNG thuộc Test
SHOW_FROM = pd.Timestamp("2026-06-01")         # dự báo hiển thị từ đầu Test trở đi
MARKET_OPEN, MARKET_CLOSE = "09:00", "14:46"    # giờ phái sinh (gồm ATC 14:30–14:45)


# ----------------------------------------------------------------------------- nạp dữ liệu và mô hình
@dataclass
class Demo:
    cfg: dict
    bundle: dict
    spot: pd.DataFrame
    fut: pd.DataFrame
    feats: np.ndarray                 # đặc trưng CHƯA chuẩn hóa, cột theo bundle["features"]
    table: pd.DataFrame = field(default=None)    # mỗi dòng: một nến VN30 được dự báo (từ SHOW_FROM)
    schedule: list = field(default_factory=list)  # các giờ nến VN30 trong ngày (HH:MM)

    @property
    def tc(self) -> dict:
        return self.bundle["trading"]

    @property
    def last_bar(self) -> pd.Timestamp:
        return self.spot["Date"].iloc[-1]


def _read_frames(cfg: dict, data_dir: Path):
    spot = load_prices(data_dir / cfg["data"]["prices"])
    fut = load_futures(data_dir / cfg["data"]["futures"])
    fut["Open"] = pd.to_numeric(fut["Open"], errors="coerce")
    for c in ("High", "Low"):
        fut[c] = pd.to_numeric(fut[c], errors="coerce")
    return spot, fut


def feature_matrix(spot: pd.DataFrame, cfg: dict, data_dir: Path, names: list) -> np.ndarray:
    X, cols = build_features(spot, cfg["features"], cfg, data_dir)
    idx = [cols.index(n) for n in names]
    return X[:, idx]


def load_demo(live: bool = True, data_dir: Path | None = None, cfg: dict | None = None,
              show_from: pd.Timestamp | None = SHOW_FROM, until: pd.Timestamp | None = None) -> Demo:
    cfg = cfg or load_config(CONFIG)
    if live and cfg["data"]["prices"].startswith("processed/"):
        cfg = live_config(cfg)
    data_dir = Path(data_dir or ROOT / "data")
    bundle = load_bundle(BUNDLE)
    spot, fut = _read_frames(cfg, data_dir)
    if until is not None:                       # giả lập "bây giờ": chỉ giữ các nến đã đóng trước thời điểm until
        bar = pd.Timedelta(minutes=5)
        spot = spot[spot["Date"] + bar <= until].reset_index(drop=True)
        fut = fut[fut["Date"] + bar <= until].reset_index(drop=True)
    feats = feature_matrix(spot, cfg, data_dir, bundle["features"])
    times = spot["Date"].dt.strftime("%H:%M")
    counts = times.value_counts()
    schedule = sorted(t for t, n in counts.items() if n >= 0.5 * counts.max())
    demo = Demo(cfg=cfg, bundle=bundle, spot=spot, fut=fut, feats=feats, schedule=schedule)
    demo.table = build_table(demo, spot["Date"].min() if show_from is None else show_from)
    return demo


# ----------------------------------------------------------------------------- dự báo
@torch.no_grad()
def predict_windows(bundle: dict, feats: np.ndarray, ends: np.ndarray, lengths: np.ndarray,
                    batch: int = 2048) -> np.ndarray:
    """Dự báo log-return cho các cửa sổ feats[end-len : end] (chuẩn hóa như lúc train, đệm 0 ở cuối)."""
    L = bundle["hp"]["lookback"]
    mu, sd = np.asarray(bundle["feat_mu"]), np.asarray(bundle["feat_sd"])
    z = ((feats - mu) / sd).astype(np.float32)
    out = np.empty(len(ends))
    for s in range(0, len(ends), batch):
        e, ln = ends[s:s + batch], lengths[s:s + batch]
        X = np.zeros((len(e), L, z.shape[1]), dtype=np.float32)
        for k, (j, n) in enumerate(zip(e, ln)):
            X[k, :n] = z[j - n:j]
        xt, lt = torch.from_numpy(X), torch.from_numpy(ln.astype(np.int64))
        preds = np.mean([net(xt, lt).numpy() for net in bundle["nets"]], axis=0)
        out[s:s + batch] = preds * bundle["y_std"] + bundle["y_mean"]
    return out


def build_table(demo: Demo, start: pd.Timestamp) -> pd.DataFrame:
    """Bảng theo nến VN30 j (pos >= 1, Date >= start): dự báo, giá khớp F1M, f̂, ngưỡng, tín hiệu."""
    spot, b = demo.spot, demo.bundle
    L = b["hp"]["lookback"]
    pos = spot["pos"].to_numpy()
    j = np.where((pos >= 1) & (spot["Date"] >= start).to_numpy())[0]
    lengths = np.minimum(pos[j], L)
    r_hat = predict_windows(b, demo.feats, j, lengths)
    tab = execution_table(spot, j, demo.fut)
    c = b["calibration"]
    tab["r_hat"] = r_hat
    tab["prev_close"] = spot["Close"].to_numpy()[j - 1]
    tab["actual_close"] = spot["Close"].to_numpy()[j]
    tab["pred_close"] = tab["prev_close"] * np.exp(r_hat)
    tab["f_hat_bps"] = (c["a"] + c["b"] * r_hat) * 1e4
    tab["threshold_bps"] = threshold_bps(tab["ref_price"].to_numpy(float), demo.tc, b["z"], c["resid_std_bps"])
    tab["signal"] = make_signals(tab["f_hat_bps"].to_numpy(), tab["ref_price"].to_numpy(float), b["z"],
                                 c["resid_std_bps"], demo.tc)
    tab.loc[~tab["tradable"], "signal"] = 0
    tab["in_test"] = (tab["Date"] >= TEST_START) & (tab["Date"] < TEST_END)
    tab["after_test"] = tab["Date"] >= TEST_END
    tab["position"] = positions(tab)
    return tab


def threshold_bps(ref_price, tc, z, resid_std_bps, **kw):
    ref = np.asarray(ref_price, float)
    out = np.full(ref.shape, np.nan)
    ok = np.isfinite(ref)
    out[ok] = roundtrip_cost_bps(ref[ok], tc, **kw) + tc["safety_buffer_bps"] + z * resid_std_bps
    return out


def positions(tab: pd.DataFrame) -> np.ndarray:
    """Hướng vị thế (+1/−1/0) SAU khi xử lý nến j, đúng quy tắc của backtest: HOLD giữ nguyên, cuối phiên đóng hết."""
    out = np.zeros(len(tab), int)
    cur = 0
    sig, ok, last = tab["signal"].to_numpy(), tab["tradable"].to_numpy(), tab["last_of_day"].to_numpy()
    for i in range(len(tab)):
        if tab["first_of_day"].iat[i]:
            cur = 0
        if ok[i] and sig[i] != 0:
            cur = int(sig[i])
        out[i] = 0 if last[i] else cur
    return out


def next_bar_time(demo: Demo, ts: pd.Timestamp):
    """Giờ của nến VN30 kế tiếp trong CÙNG phiên, hoặc None nếu ts là nến cuối phiên."""
    hhmm = ts.strftime("%H:%M")
    later = [t for t in demo.schedule if t > hhmm]
    return None if not later else pd.Timestamp(f"{ts.date()} {later[0]}")


def forecast_next(demo: Demo) -> dict | None:
    """Dự báo cho nến VN30 kế tiếp sau nến cuối cùng đã có (dùng khi thị trường đang mở)."""
    spot, b = demo.spot, demo.bundle
    n = len(spot)
    last = spot["Date"].iloc[-1]
    nxt = next_bar_time(demo, last)
    if nxt is None:
        return None
    pos_next = int(spot["pos"].iloc[-1]) + 1
    ln = min(pos_next, b["hp"]["lookback"])
    r_hat = float(predict_windows(b, demo.feats, np.array([n]), np.array([ln]))[0])
    dec_ts = last + pd.Timedelta(minutes=5)
    f = demo.fut[(demo.fut["day"] == last.normalize()) & (demo.fut["Date"] + pd.Timedelta(minutes=5) <= dec_ts)]
    ref = float(f["Close"].iloc[-1]) if len(f) else np.nan
    c = b["calibration"]
    f_bps = (c["a"] + c["b"] * r_hat) * 1e4
    thr = float(threshold_bps([ref], demo.tc, b["z"], c["resid_std_bps"])[0])
    sig = 0 if not np.isfinite(thr) else (1 if f_bps > thr else -1 if f_bps < -thr else 0)
    prev_close = float(spot["Close"].iloc[-1])
    return {"Date": nxt, "dec_ts": dec_ts, "r_hat": r_hat, "prev_close": prev_close,
            "pred_close": prev_close * np.exp(r_hat), "f_hat_bps": f_bps, "threshold_bps": thr,
            "ref_price": ref, "signal": sig}


# ----------------------------------------------------------------------------- giải thích
def snapshot(demo: Demo, dec_ts: pd.Timestamp) -> dict:
    """Dữ liệu đã biết tại thời điểm quyết định dec_ts (nến VN30 và F1M đã đóng)."""
    s = demo.spot[demo.spot["Date"] + pd.Timedelta(minutes=5) <= dec_ts].iloc[-1]
    day = dec_ts.normalize()
    f = demo.fut[(demo.fut["day"] == day) & (demo.fut["Date"] + pd.Timedelta(minutes=5) <= dec_ts)]
    out = {"spot_close": float(s["Close"]), "spot_bar": s["Date"], "fut_close": np.nan, "fut_ret_pct": np.nan,
           "basis_pts": np.nan, "expiry": bool((day.dayofweek == 3) and 15 <= day.day <= 21)}
    if len(f):
        out["fut_close"] = float(f["Close"].iloc[-1])
        out["basis_pts"] = out["fut_close"] - out["spot_close"]
        if len(f) >= 2:
            out["fut_ret_pct"] = (f["Close"].iloc[-1] / f["Close"].iloc[-2] - 1) * 100
    return out


def _vn(x: float, nd: int) -> str:
    return f"{x:,.{nd}f}".replace(",", "§").replace(".", ",").replace("§", ".")


def reasons(snap: dict, f_hat_bps: float, thr_bps: float, signal: int) -> list[str]:
    out = []
    fr = snap.get("fut_ret_pct")
    if fr is not None and np.isfinite(fr):
        if fr >= 0.1:
            out.append(f"Hợp đồng tương lai vừa tăng {_vn(fr, 2)}% trong 5 phút; VN30 thường đi theo sau vài phút.")
        elif fr <= -0.1:
            out.append(f"Hợp đồng tương lai vừa giảm {_vn(abs(fr), 2)}% trong 5 phút; VN30 thường đi theo sau vài phút.")
        else:
            sign = "+" if fr > 0 else ""
            out.append(f"Hợp đồng tương lai gần như đi ngang ({sign}{_vn(fr, 2)}%), chưa kéo VN30 theo hướng rõ ràng.")
    bp = snap.get("basis_pts")
    if bp is not None and np.isfinite(bp):
        side = "cao hơn" if bp >= 0 else "thấp hơn"
        out.append(f"Phái sinh đang {side} chỉ số cơ sở {_vn(abs(bp), 1)} điểm (basis).")
    if np.isfinite(thr_bps):
        if signal == 0:
            out.append(f"Dự báo biến động của VN30F1M ({_vn(abs(f_hat_bps), 1)} bps) nhỏ hơn chi phí một lần mua bán "
                       f"cộng đệm an toàn ({_vn(thr_bps, 1)} bps).")
        else:
            out.append(f"Dự báo biến động của VN30F1M ({_vn(abs(f_hat_bps), 1)} bps) vượt ngưỡng chi phí ({_vn(thr_bps, 1)} bps).")
    if snap.get("expiry"):
        out.append("Hôm nay là ngày đáo hạn VN30F1M, biến động có thể bất thường.")
    return out


# ----------------------------------------------------------------------------- chiến lược và chi phí
def cost_config(tc: dict, broker_fee: float | None = None, vsdc_per_side: bool = True) -> dict:
    out = copy.deepcopy(tc)
    if broker_fee is not None:
        out["broker_fee_side"] = broker_fee
    if not vsdc_per_side:
        out["vsdc_fee_side"] = 0
    return out


def test_slice(demo: Demo) -> pd.DataFrame:
    return demo.table[demo.table["in_test"]].reset_index(drop=True)


def run_strategies(demo: Demo, tc: dict | None = None, slippage_ticks=None, tax=True):
    """Backtest chiến lược mô hình và 3 chuẩn so sánh trên Test (tín hiệu tính lại theo chi phí đã chọn)."""
    tc = tc or demo.tc
    t = test_slice(demo)
    c = demo.bundle["calibration"]
    sig = make_signals(t["f_hat_bps"].to_numpy(), t["ref_price"].to_numpy(float), demo.bundle["z"],
                       c["resid_std_bps"], tc, slippage_ticks, tax)
    sigs = {"BiLSTM": sig, **benchmark_signals(demo.spot, t)}
    out = {}
    for name, s in sigs.items():
        res, det = backtest(t, s, tc, slippage_ticks, tax, keep_detail=True)
        out[name] = {"summary": res, "equity": pd.Series(det["equity_bar"], index=t["Date"]), "trades": det["trades"]}
    return out


def monthly_margin_fee(dates: pd.Series, fee: float = 100_000) -> float:
    return fee * pd.to_datetime(dates).dt.to_period("M").nunique()


# ----------------------------------------------------------------------------- số liệu của paper (đọc từ file)
def read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, encoding="utf-8-sig")


def paper_trading_tables() -> dict:
    return {"benchmarks": read_csv(RUN / "backtest_mo_hinh_va_chuan.csv"),
            "sensitivity": read_csv(RUN / "do_nhay_chi_phi_test.csv"),
            "sensitivity_5b": read_csv(RUN_5B / "do_nhay_chi_phi_test.csv") if (RUN_5B / "do_nhay_chi_phi_test.csv").exists() else None,
            "f1m_da": read_csv(RUN / "du_bao_F1M.csv"),
            "spot_metrics": read_csv(RUN / "du_bao_chi_so_theo_doan.csv"),
            "z": read_csv(RUN / "chon_z_val_strategy.csv"),
            "trades": read_csv(RUN / "test_danh_sach_lenh.csv"),
            "dm": read_csv(RUN / "diebold_mariano_test.csv")}


def paper_numbers() -> dict:
    return json.loads(PAPER_NUMBERS.read_text(encoding="utf-8").replace("NaN", "null"))


def markdown_tables(path: Path = ABLATION_MD) -> dict[str, pd.DataFrame]:
    """Đọc các bảng markdown trong tong_hop_ablation.md, khóa là tiêu đề '## ...' đứng trước bảng."""
    lines = path.read_text(encoding="utf-8").splitlines()
    out, title, rows = {}, None, []

    def flush():
        if title and len(rows) >= 2:
            head = rows[0]
            out[title] = pd.DataFrame([r for r in rows[2:] if len(r) == len(head)], columns=head)

    for ln in lines + [""]:
        if ln.startswith("## "):
            flush(); title, rows = re.sub(r"^##\s*", "", ln).strip(), []
        elif ln.strip().startswith("|"):
            rows.append([c.strip() for c in ln.strip().strip("|").split("|")])
        elif rows:
            flush(); rows = []
    return out


# ----------------------------------------------------------------------------- dữ liệu cho màn hình giao dịch thử
SIM_COSTS = {"hnx_fee_side": 2700, "broker_fee_side": 2000, "vsdc_fee_side": 0, "tax_rate": 0.001,
             "tax_base_factor": 0.5, "im_rate": 0.17, "multiplier": 100_000, "tick_size": 0.1, "slippage_ticks": 1,
             "initial_capital": 100_000_000, "capital_utilization": 0.8, "margin_safety_factor": 1.25,
             "max_contracts_ai": 5}


def _bars(df: pd.DataFrame) -> list[dict]:
    return [{"t": d.strftime("%H:%M"), "o": round(float(o), 2), "h": round(float(h), 2), "l": round(float(lo), 2),
             "c": round(float(c), 2), "v": float(v)}
            for d, o, h, lo, c, v in zip(df["Date"], df["Open"], df["High"], df["Low"], df["Close"], df["Volume"])]


def day_payload(demo: Demo, day, live_next: dict | None = None) -> dict:
    """Mọi thứ màn hình giao dịch thử cần cho một phiên: nến VN30 và VN30F1M, quyết định của AI ở từng thời điểm
    (kèm giải thích bằng tiền), chi phí mô phỏng. Không chứa thông tin của nến chưa đóng tại thời điểm quyết định:
    phía trình duyệt chỉ hiện quyết định khi đồng hồ phát lại đã tới dec_ts."""
    day = pd.Timestamp(day).normalize()
    s = demo.spot[demo.spot["day"] == day]
    f = demo.fut[demo.fut["day"] == day].dropna(subset=["Open", "Close"])
    t = demo.table[demo.table["day"] == day]
    mult = demo.tc["multiplier"]
    dec = []
    rows = [r for _, r in t.iterrows()]
    if live_next is not None:
        rows.append(pd.Series({**live_next, "actual_close": np.nan}))
    for r in rows:
        ref = float(r["ref_price"]) if np.isfinite(r["ref_price"]) else float(r["prev_close"])
        notional = ref * mult
        snap = snapshot(demo, pd.Timestamp(r["dec_ts"]))
        dec.append({
            "dec": pd.Timestamp(r["dec_ts"]).strftime("%H:%M"), "target": pd.Timestamp(r["Date"]).strftime("%H:%M"),
            "signal": int(r["signal"]), "f_bps": round(float(r["f_hat_bps"]), 3),
            "thr_bps": round(float(r["threshold_bps"]), 3) if np.isfinite(r["threshold_bps"]) else None,
            "gain_vnd": round(abs(float(r["f_hat_bps"])) / 1e4 * notional),
            "cost_vnd": round(float(r["threshold_bps"]) / 1e4 * notional) if np.isfinite(r["threshold_bps"]) else None,
            "prev": round(float(r["prev_close"]), 2), "pred": round(float(r["pred_close"]), 2),
            "actual": None if not np.isfinite(r.get("actual_close", np.nan)) else round(float(r["actual_close"]), 2),
            "reasons": reasons(snap, float(r["f_hat_bps"]), float(r["threshold_bps"]), int(r["signal"])),
        })
    in_test = bool((day >= TEST_START) and (day < TEST_END))
    return {"day": day.strftime("%d/%m/%Y"), "iso": day.strftime("%Y-%m-%d"), "paper_ref": paper_reference(), "dow": ["Thứ Hai", "Thứ Ba", "Thứ Tư", "Thứ Năm", "Thứ Sáu", "Thứ Bảy",
                                                       "Chủ Nhật"][day.dayofweek],
            "vn30": _bars(s), "f1m": _bars(f), "decisions": dec, "costs": SIM_COSTS,
            "period": "test" if in_test else ("after" if day >= TEST_END else "before"),
            "live": live_next is not None}


def paper_reference() -> dict | None:
    """Chỉ số của AI trên toàn bộ Test bước 5 (Table IV của bài báo), để so với kết quả người dùng tự giao dịch."""
    try:
        b = read_csv(RUN / "backtest_mo_hinh_va_chuan.csv")
    except FileNotFoundError:
        return None
    r = b[(b["segment"] == "Test") & b["strategy"].str.startswith("BiLSTM")].iloc[0]
    nz = lambda x: None if pd.isna(x) else float(x)  # noqa: E731
    out = {"ret": nz(r["Net_Return_pct"]), "dd": nz(r["Max_Drawdown_pct"]), "win": nz(r["Win_Rate_pct"]),
           "trades": int(r["Closed_Trades"]), "sharpe": nz(r["Daily_Sharpe"])}
    # Độ chính xác hướng: đọc từ bảng chỉ số đã lưu, không gõ cứng trong giao diện.
    try:
        m = read_csv(RUN / "du_bao_chi_so_theo_doan.csv")
        row = m[(m["model"] == "BiLSTM_full") & (m["segment"] == "Test")]
        out["spot_da"] = float(row["DA"].iloc[0]) if len(row) and pd.notna(row["DA"].iloc[0]) else None
    except Exception:  # noqa: BLE001
        out["spot_da"] = None
    try:
        f = read_csv(RUN / "du_bao_F1M.csv")
        row = f[f["segment"] == "Test"]
        out["f1m_da"] = float(row["F1M_DA_pct"].iloc[0]) if len(row) else None
    except Exception:  # noqa: BLE001
        out["f1m_da"] = None
    return out
