"""Bước 5: tín hiệu BUY/HOLD/SELL trên VN30F1M và backtest có chi phí (phí, trượt giá, thuế), có kiểm định thống kê.

THỜI ĐIỂM (không dùng thông tin tương lai), với nến VN30 cần dự báo j (pos >= 1):
- Quyết định lúc nến VN30 j−1 đóng: dec_ts = Date[j−1] + 5 phút. Dự báo của j chỉ dùng cửa sổ <= j−1.
- Giá tham chiếu để tính ngưỡng chi phí: Close của nến F1M cuối cùng đã ĐÓNG trước hoặc đúng dec_ts.
- Khớp lệnh (khi đổi vị thế): Open của nến F1M đầu tiên bắt đầu từ dec_ts trở đi, trong cùng ngày.
- Đánh giá (mark-to-market): Close của nến F1M cuối cùng có Date <= Date[j], cùng ngày.
- Nến j cuối ngày: sau khi đánh giá, đóng mọi vị thế tại giá đó (không giữ qua đêm, nên không dính bước nhảy
  khi chuyển hợp đồng F1M).

QUY TẮC TÍN HIỆU: f̂ = a + b·r̂ (r̂: log-return VN30 dự báo; a, b fit trên Val-Calibration).
  ngưỡng (bps) = chi phí khứ hồi (bps, theo giá tham chiếu) + buffer + z × độ lệch chuẩn phần dư calibration
  f̂ > +ngưỡng: BUY (giữ/đảo sang LONG); f̂ < −ngưỡng: SELL (giữ/đảo sang SHORT); còn lại: HOLD (giữ nguyên).

CHI PHÍ mỗi hợp đồng mỗi chiều: phí (HNX + VSDC + môi giới) + trượt giá (số tick × 0,1 điểm × 100.000đ)
  + thuế = tax_rate × giá × hệ số nhân × tỷ lệ ký quỹ × tax_base_factor (giả định, xem configs/5_giao_dich_f1m.yaml).
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from vn30.m2_4_du_bao.stats_tests import diebold_mariano


# ----------------------------------------------------------------------------- bảng thời điểm khớp lệnh
def execution_table(spot: pd.DataFrame, target_idx: np.ndarray, fut: pd.DataFrame) -> pd.DataFrame:
    """Mỗi dòng là một nến VN30 cần dự báo j, kèm giá F1M dùng để khớp/đánh giá."""
    t = pd.DataFrame({"j": target_idx,
                      "Date": spot["Date"].to_numpy()[target_idx],
                      "dec_ts": spot["Date"].to_numpy()[target_idx - 1] + np.timedelta64(5, "m")})
    t["day"] = t["Date"].dt.normalize()
    f = fut[["Date", "Open", "Close"]].copy()
    f["day"] = f["Date"].dt.normalize()
    f = f.sort_values("Date")

    ent = pd.merge_asof(t.sort_values("dec_ts")[["j", "dec_ts", "day"]],
                        f.rename(columns={"Date": "entry_bar"})[["entry_bar", "day", "Open"]],
                        left_on="dec_ts", right_on="entry_bar", by="day", direction="forward")
    mrk = pd.merge_asof(t.sort_values("Date")[["j", "Date", "day"]],
                        f.rename(columns={"Date": "mark_bar"})[["mark_bar", "day", "Close"]],
                        left_on="Date", right_on="mark_bar", by="day", direction="backward")
    # bar F1M bắt đầu ở (dec_ts − 5 phút) đóng đúng lúc dec_ts: Close của nó là giá đã biết khi quyết định
    f_ref = f.assign(close_ts=f["Date"] + pd.Timedelta(minutes=5))
    ref = pd.merge_asof(t.sort_values("dec_ts")[["j", "dec_ts", "day"]],
                        f_ref[["close_ts", "day", "Close"]].rename(columns={"Close": "ref_price"}),
                        left_on="dec_ts", right_on="close_ts", by="day", direction="backward")
    t = (t.merge(ent[["j", "entry_bar", "Open"]], on="j").merge(mrk[["j", "mark_bar", "Close"]], on="j")
          .merge(ref[["j", "ref_price"]], on="j"))
    t = t.rename(columns={"Open": "entry_price", "Close": "mark_price"}).sort_values("j").reset_index(drop=True)
    ok = (t["entry_bar"].notna() & t["mark_bar"].notna() & t["ref_price"].notna()
          & (t["entry_bar"] <= t["Date"]) & (t["mark_bar"] >= t["entry_bar"]))
    t["tradable"] = ok.to_numpy()
    t["last_of_day"] = t["day"].ne(t["day"].shift(-1)).to_numpy()
    t["first_of_day"] = t["day"].ne(t["day"].shift(1)).to_numpy()
    # lợi suất F1M thực tế trên đúng khoảng nắm giữ của nến j (dùng để fit calibration và chấm DA của F1M)
    t["f1m_logret"] = np.where(ok, np.log(t["mark_price"] / t["entry_price"]), np.nan)
    return t


# ----------------------------------------------------------------------------- chi phí
def cost_per_side(price, tc: dict, slippage_ticks=None, tax=True):
    """(phí, trượt giá, thuế) cho 1 hợp đồng 1 chiều, VNĐ."""
    ticks = tc["slippage_ticks"] if slippage_ticks is None else slippage_ticks
    fee = tc["hnx_fee_side"] + tc["vsdc_fee_side"] + tc["broker_fee_side"]
    slip = ticks * tc["tick_size"] * tc["multiplier"]
    tx = (tc["tax_rate"] * price * tc["multiplier"] * tc["im_rate"] * tc["tax_base_factor"]) if tax else 0.0
    return fee, slip, tx


def roundtrip_cost_bps(price, tc, slippage_ticks=None, tax=True):
    fee, slip, tx = cost_per_side(price, tc, slippage_ticks, tax)
    return 2 * (fee + slip + tx) / (price * tc["multiplier"]) * 1e4


def make_signals(f_hat_bps, ref_price, z, resid_std_bps, tc, slippage_ticks=None, tax=True):
    thr = roundtrip_cost_bps(ref_price, tc, slippage_ticks, tax) + tc["safety_buffer_bps"] + z * resid_std_bps
    return np.where(f_hat_bps > thr, 1, np.where(f_hat_bps < -thr, -1, 0)).astype(int)


# ----------------------------------------------------------------------------- backtest
def backtest(tab: pd.DataFrame, signals: np.ndarray, tc: dict, slippage_ticks=None, tax=True,
             hold_keeps=True, keep_detail=False):
    """Mô phỏng theo từng nến. signals: +1 BUY, −1 SELL, 0 HOLD (giữ nguyên nếu hold_keeps)."""
    mult, cap0 = tc["multiplier"], tc["initial_capital"]
    entry, mark = tab["entry_price"].to_numpy(float), tab["mark_price"].to_numpy(float)
    tradable, last, first = (tab[c].to_numpy() for c in ("tradable", "last_of_day", "first_of_day"))
    day = tab["day"].to_numpy()
    n = len(tab)
    equity, pos, last_mark = float(cap0), 0, np.nan
    fees = slips = taxes = gross = 0.0
    eq_bar = np.empty(n)
    trades, cur = [], None
    day_pnl, day_start_eq, day_rows = {}, {}, []

    def side_cost(price, k):
        fe, sl, tx = cost_per_side(price, tc, slippage_ticks, tax)
        return fe * k, sl * k, tx * k

    for i in range(n):
        if first[i]:
            day_start_eq[day[i]] = equity
            last_mark = np.nan
        sig = int(signals[i]) if tradable[i] else 0
        cur_dir = int(np.sign(pos))
        want = sig if sig != 0 else (cur_dir if hold_keeps else 0)
        if not tradable[i]:
            want = cur_dir                              # không khớp được: giữ nguyên
        if want != cur_dir:
            px = entry[i]
            if pos != 0:                                 # đóng vị thế cũ
                g = pos * (px - last_mark) * mult
                fe, sl, tx = side_cost(px, abs(pos))
                gross += g; fees += fe; slips += sl; taxes += tx
                equity += g - fe - sl - tx
                cur["pnl"] += g - fe - sl - tx
                cur["exit"] = px; cur["exit_date"] = tab["Date"].iat[i]
                trades.append(cur); cur = None
                pos = 0
            if want != 0:                                # mở vị thế mới
                k = int(min(tc["max_contracts"],
                            math.floor(equity * tc["capital_utilization"] /
                                       (px * mult * tc["im_rate"] * tc["margin_safety_factor"]))))
                if k > 0:
                    fe, sl, tx = side_cost(px, k)
                    fees += fe; slips += sl; taxes += tx
                    equity -= fe + sl + tx
                    pos = want * k
                    cur = {"dir": want, "contracts": k, "entry": px, "entry_date": tab["Date"].iat[i],
                           "pnl": -(fe + sl + tx)}
            last_mark = px
        if pos != 0 and tradable[i]:                     # đánh giá theo Close
            g = pos * (mark[i] - last_mark) * mult
            gross += g; equity += g
            cur["pnl"] += g
            last_mark = mark[i]
        if last[i] and pos != 0:                         # đóng cuối phiên tại giá đánh giá
            px = last_mark
            fe, sl, tx = side_cost(px, abs(pos))
            fees += fe; slips += sl; taxes += tx
            equity -= fe + sl + tx
            cur["pnl"] -= fe + sl + tx
            cur["exit"] = px; cur["exit_date"] = tab["Date"].iat[i]
            trades.append(cur); cur = None
            pos = 0
        eq_bar[i] = equity
        if last[i]:
            day_pnl[day[i]] = equity - day_start_eq[day[i]]

    days = pd.Series(day_pnl)
    sod = pd.Series(day_start_eq).reindex(days.index)
    dret = days / sod
    peak = np.maximum.accumulate(np.r_[cap0, eq_bar])
    dd = (np.r_[cap0, eq_bar] - peak) / peak
    tr = pd.DataFrame(trades)
    wins = tr["pnl"][tr["pnl"] > 0].sum() if len(tr) else 0.0
    losses = -tr["pnl"][tr["pnl"] < 0].sum() if len(tr) else 0.0
    net = equity - cap0
    res = {
        "Net_PnL_VND": net, "Net_Return_pct": net / cap0 * 100, "Gross_PnL_VND": gross,
        "Fees_VND": fees, "Slippage_VND": slips, "Tax_VND": taxes,
        "Closed_Trades": int(len(tr)), "Long_Trades": int((tr["dir"] > 0).sum()) if len(tr) else 0,
        "Short_Trades": int((tr["dir"] < 0).sum()) if len(tr) else 0,
        "Win_Rate_pct": float((tr["pnl"] > 0).mean() * 100) if len(tr) else np.nan,
        "Profit_Factor": float(wins / losses) if losses > 0 else (np.inf if wins > 0 else np.nan),
        "Daily_Sharpe": float(dret.mean() / dret.std(ddof=1) * np.sqrt(252)) if dret.std(ddof=1) > 0 else np.nan,
        "Max_Drawdown_pct": float(dd.min() * 100),
        "Days": int(len(days)), "Days_Traded": int((days != 0).sum()),
        "BUY_Signals": int((signals == 1).sum()), "SELL_Signals": int((signals == -1).sum()),
        "HOLD_Signals": int((signals == 0).sum()),
    }
    if len(days) > 2 and days.std() > 0:
        r = diebold_mariano(days.to_numpy(float), np.zeros(len(days)))
        res["p_mean_daily_pnl_ne_0_NW"] = r["p_value"]
    else:
        res["p_mean_daily_pnl_ne_0_NW"] = np.nan
    if keep_detail:
        return res, {"equity_bar": eq_bar, "daily_pnl": days, "trades": tr}
    return res


def permutation_pvalue(tab, signals, tc, n_perm: int, seed: int, **kw):
    """Giữ nguyên THỜI ĐIỂM và SỐ LƯỢNG tín hiệu BUY/SELL, chỉ xáo trộn chiều của chúng.

    Trả lời câu hỏi: lãi đến từ việc đoán đúng chiều, hay chỉ từ việc vào lệnh ở những thời điểm/giai đoạn nhất
    định? p = (1 + số lần ngẫu nhiên >= mô hình) / (1 + n_perm).
    """
    base = backtest(tab, signals, tc, **kw)["Net_PnL_VND"]
    nz = np.flatnonzero(signals != 0)
    if len(nz) == 0:
        return np.nan, base, np.array([])
    rng = np.random.default_rng(seed)
    vals = signals[nz]
    sims = np.empty(n_perm)
    for r in range(n_perm):
        s = signals.copy()
        s[nz] = rng.permutation(vals)
        sims[r] = backtest(tab, s, tc, **kw)["Net_PnL_VND"]
    return float((1 + np.sum(sims >= base)) / (1 + n_perm)), base, sims


# ----------------------------------------------------------------------------- chuẩn so sánh
def benchmark_signals(spot: pd.DataFrame, tab: pd.DataFrame) -> dict:
    close = spot["Close"].astype(float)
    ema_fast, ema_slow = close.ewm(span=9, adjust=False).mean(), close.ewm(span=21, adjust=False).mean()
    prev = tab["j"].to_numpy() - 1                       # chỉ dùng EMA tới nến j−1
    ema = np.where(ema_fast.to_numpy()[prev] > ema_slow.to_numpy()[prev], 1, -1)
    bh = np.where(tab["first_of_day"].to_numpy(), 1, 0)
    return {"EMA9_21": ema.astype(int), "Daily_BuyHold": bh.astype(int), "NoTrade": np.zeros(len(tab), int)}


# ----------------------------------------------------------------------------- calibration
def fit_calibration(r_hat, f_actual):
    m = np.isfinite(r_hat) & np.isfinite(f_actual)
    x, y = r_hat[m], f_actual[m]
    b = float(np.cov(x, y, ddof=1)[0, 1] / np.var(x, ddof=1))
    a = float(y.mean() - b * x.mean())
    resid = y - (a + b * x)
    return {"a": a, "b": b, "resid_std_bps": float(resid.std(ddof=1) * 1e4), "n": int(m.sum()),
            "r2": float(1 - resid.var() / y.var())}
