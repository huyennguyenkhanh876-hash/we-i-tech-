"""Trang "Tín hiệu và backtest (module 6)": kết quả bàn giao của module [6].

Khác hẳn trang "Tín hiệu giao dịch" của bài báo: ở đây tín hiệu phải qua xác nhận của 4 chỉ báo và có kế hoạch
rủi ro (Entry / SL / TP / R:R). Giai đoạn là Val_Select, không phải tập Test đã khóa của bước 5.
"""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from vn30.m2_6_web_demo import module6 as M
from vn30.m2_6_web_demo import ui


def _call(fn, rules: str, *args):
    """Gọi hàm của adapter với bộ quy tắc; lùi về chữ ký cũ nếu adapter chưa hỗ trợ."""
    try:
        return fn(*args, rules=rules)
    except TypeError:
        return fn(*args)


def _rule_sets() -> dict[str, dict]:
    sets = getattr(M, "RULE_SETS", None) or {}
    if sets:
        return sets
    return {getattr(M, "DEFAULT_RULE_SET", "chot"): {}}


def _rule_label(rules: str) -> str:
    d = _rule_sets().get(rules) or {}
    return d.get("label") or d.get("nhãn") or d.get("ten") or rules


def _rule_pick() -> str:
    keys = list(_rule_sets())
    default = getattr(M, "DEFAULT_RULE_SET", keys[0])
    if len(keys) == 1:
        return keys[0]
    idx = keys.index(default) if default in keys else 0
    return st.radio("Bộ quy tắc áp dụng", keys, index=idx, horizontal=True,
                    format_func=_rule_label,
                    help="Cùng một động cơ của module 6. Hai bộ chỉ khác nhau ở ba tham số quy tắc.")


def _rule_note(rules: str) -> None:
    d = _rule_sets().get(rules) or {}
    desc = d.get("description") or d.get("mô tả") or d.get("mo_ta")
    if desc:
        st.caption(desc)


@st.cache_data(show_spinner=False)
def _signals(rules: str) -> pd.DataFrame:
    return _call(M.signals, rules)


@st.cache_data(show_spinner=False)
def _comparison(rules: str) -> pd.DataFrame:
    return _call(M.comparison, rules)


@st.cache_data(show_spinner=False)
def _equity_all(rules: str) -> dict[str, pd.DataFrame]:
    return {s: _call(M.equity, rules, s) for s in M.STRATEGIES}


def _money(v) -> str:
    return "—" if v is None or pd.isna(v) else ui.money(v)


def _num(v, nd: int = 1) -> str:
    return "—" if v is None or pd.isna(v) else ui.num(v, nd)


def _signals_block(rules: str) -> None:
    df = _signals(rules)
    if df.empty:
        st.subheader("Tín hiệu có kế hoạch rủi ro")
        st.info("Giai đoạn này không có lần nào AI gợi ý vào lệnh, nên chưa có bảng tín hiệu.")
        return
    n_risk = int(df["SL"].notna().sum())
    n_buy_ok = int(((df["Tín hiệu"] == "MUA") & df["SL"].notna()).sum()) if "Tín hiệu" in df else 0
    st.subheader("Tín hiệu có kế hoạch rủi ro")
    buy_note = (f"Trong đó có {n_buy_ok} tín hiệu MUA và {n_risk - n_buy_ok} tín hiệu BÁN đủ xác nhận."
                if n_buy_ok > 0 else "Không có lần nào AI gợi ý MUA đủ xác nhận trong giai đoạn này.")
    st.caption(f"Trong {len(df)} lần AI gợi ý vào lệnh, **{n_risk} lần** đủ xác nhận (≥3/4 chỉ báo) và có kế hoạch "
               f"rủi ro; số còn lại bị chỉ báo loại nên thành ĐỨNG NGOÀI. {buy_note}")
    show = pd.DataFrame({
        "Thời điểm": df["Thời điểm quyết định"].dt.strftime("%d/%m/%Y %H:%M"),
        "AI gợi ý": df["AI gợi ý"], "Tín hiệu": df["Tín hiệu"], "Xác nhận": df["Xác nhận"],
        "Entry": df["Entry"].map(_num), "SL": df["SL"].map(_num), "TP": df["TP"].map(_num),
        "R/R": df["R/R"].map(lambda v: _num(v, 2)), "Số HĐ": df["Số HĐ"].map(lambda v: _num(v, 0)),
        "Rủi ro": df["Rủi ro (đ)"].map(_money),
    })
    # Hai cột kỹ thuật chỉ hiện ở chế độ chuyên gia (bảng 11 cột sẽ bị cắt ở màn hình 1200px)
    if ui.expert():
        show.insert(4, "Ngưỡng", df["Ngưỡng"].map(lambda v: _num(v, 2)))
        show.insert(4, "Điểm kỳ vọng", df["Điểm kỳ vọng"].map(lambda v: _num(v, 2)))
    st.dataframe(show, hide_index=True, use_container_width=True)
    st.caption("Rủi ro tính theo 1% vốn và khoảng cách SL = 1,5 × ATR; TP = 3 × ATR nên R/R luôn bằng 2,0. "
               "Giá tính bằng điểm chỉ số, tiền theo nghìn đồng.")

    with st.expander("Xem 4 chỉ báo xác nhận và lời giải thích của một tín hiệu"):
        labels = df["Thời điểm quyết định"].dt.strftime("%d/%m/%Y %H:%M").tolist()
        pick = st.selectbox("Chọn tín hiệu", labels, index=0)
        det = M.signal_detail(df.iloc[labels.index(pick)]["id"])
        if det is None:
            st.caption("Không tìm thấy bản ghi.")
            return
        st.markdown(f"**{det['signal']}** · AI gợi ý {det['ai_raw_signal']} · xác nhận "
                    f"{det['confirmations']}/{len(det['indicator_checks'])} (cần {det['min_confirmations']})")
        st.dataframe(pd.DataFrame([{"Chỉ báo": c["indicator"], "Đạt": "Có" if c["passed"] else "Không",
                                    "Chi tiết": c["detail"]} for c in det["indicator_checks"]]),
                     hide_index=True, use_container_width=True)
        st.info(det["explanation"])
        r = det.get("risk")
        if r:
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Entry", _num(r["entry_price"]))
            c2.metric("Stop-loss", _num(r["stop_loss"]))
            c3.metric("Take-profit", _num(r["take_profit"]))
            c4.metric("R/R", _num(r["risk_reward"], 2))
            st.caption(f"Số hợp đồng {r['contracts']} (giới hạn bởi {r['sizing_limited_by']}) · "
                       f"rủi ro {_money(r['risk_vnd'])} = {ui.pct(r['risk_pct_of_capital'], 2)} vốn · "
                       f"ký quỹ {_money(r['margin_vnd'])}.")


def _backtest_block(rules: str) -> None:
    comp = _comparison(rules)
    st.subheader("Backtest 5 chiến lược")
    show = pd.DataFrame({
        "Chiến lược": comp["Chiến lược"],
        "Lợi nhuận": comp["total_return_pct"].map(lambda v: ui.pct(v, 2, sign=True)),
        "Tỷ lệ thắng": comp["win_rate_pct"].map(lambda v: ui.pct(v, 1)),
        "Max drawdown": comp["max_drawdown_pct"].map(lambda v: ui.pct(v, 2)),
        "Sharpe": comp["sharpe_ratio"].map(lambda v: _num(v, 2)),
        "Profit factor": comp["profit_factor"].map(lambda v: _num(v, 2)),
        "Số lệnh": comp["total_trades"].astype(int),
        "Lãi/lỗ ròng": comp["net_pnl_vnd"].map(_money),
    })
    if ui.expert():   # "Năm hoá" chỉ hiện ở chế độ chuyên gia, tránh bảng 9 cột bị cắt
        show.insert(2, "Năm hoá", comp["annualized_return_pct"].map(lambda v: ui.pct(v, 2, sign=True)))
    st.dataframe(show, hide_index=True, use_container_width=True)
    ai = comp[comp["strategy"] == "ai_bilstm"].iloc[0]
    others = comp[comp["strategy"] != "ai_bilstm"]
    all_lose = bool((others["net_pnl_vnd"] < 0).all())
    st.caption(f"Chiến lược AI + xác nhận: {ui.pct(ai['total_return_pct'], 2, sign=True)} sau {int(ai['total_trades'])} "
               f"lệnh, thắng {ui.pct(ai['win_rate_pct'], 1)}, lỗ sâu nhất {ui.pct(ai['max_drawdown_pct'], 2)}. "
               + ("Bốn chiến lược còn lại đều lỗ trên cùng giai đoạn." if all_lose
                  else "Không phải mọi chiến lược còn lại đều lỗ trên giai đoạn này."))

    eq = _equity_all(rules)
    fig = go.Figure()
    for s in M.STRATEGIES:
        d = eq[s]
        fig.add_trace(go.Scatter(x=d["time"], y=d["equity"] / 1e6, name=M.LABELS[s],
                                 line=dict(color=M.COLORS[s], width=2 if s == "ai_bilstm" else 1.2)))
    fig.update_layout(height=360, margin=dict(l=10, r=10, t=10, b=10), yaxis_title="Vốn (triệu đồng)",
                      legend=dict(orientation="h", y=-0.22))
    fig.update_xaxes(rangebreaks=ui.RANGEBREAKS)
    st.plotly_chart(ui.plotly_theme(fig), use_container_width=True)

    st.markdown("**Lệnh của chiến lược AI + xác nhận**")
    t = _call(M.trades, rules, "ai_bilstm")
    if t.empty:
        st.info("Chiến lược AI + xác nhận chưa mở lệnh nào trong giai đoạn Val_Select này.")
        return
    st.dataframe(pd.DataFrame({
        "Vào": t["entry_time"].dt.strftime("%d/%m %H:%M"), "Ra": t["exit_time"].dt.strftime("%d/%m %H:%M"),
        "Chiều": t["side"].map({"BUY": "MUA", "SELL": "BÁN"}).fillna(t["side"]),
        "Số HĐ": t["contracts"], "Giá vào": t["entry_fill"].map(_num), "Giá ra": t["exit_fill"].map(_num),
        "SL": t["stop_loss"].map(_num), "TP": t["take_profit"].map(_num),
        "Lý do thoát": t["Lý do thoát"], "Lãi/lỗ ròng": t["net_pnl"].map(_money),
    }), hide_index=True, use_container_width=True)


def _replication_block() -> None:
    rep = M.replication()
    st.subheader("Đối chiếu với bộ mô hình dự báo 5 phút")
    m = rep.get("metrics") or {}
    pnl_val = m.get("net_pnl_vnd", {}).get("forecast_module")
    if rep.get("all_match") and m:
        st.success("Module 6 tái lập **đúng** kết quả khung 5 phút (BiLSTM) của bộ mô hình dự báo: "
                   f"lãi/lỗ ròng {_money(pnl_val)}, "
                   f"{int(m['total_trades']['forecast_module'])} lệnh, "
                   f"Sharpe {_num(m['daily_sharpe']['forecast_module'], 2)}.")
    else:
        st.warning("Module 6 chưa khớp hoàn toàn với kết quả của bộ mô hình dự báo.")
    st.caption(f"Lưu ý để không nhầm: con số {_money(pnl_val)} ở trên là kết quả thoát đúng kỳ hạn 5 phút "
               "(không SL/TP) của mô hình BiLSTM 5 phút. Còn dòng “AI thô” trong bảng backtest của module 6 áp dụng "
               "SL/TP theo ATR và thoát cuối phiên cho cả tín hiệu thô — hai cơ chế thoát khác nhau.")


def _config_block(rules: str) -> None:
    c = _call(M.config, rules)
    with st.expander("Cấu hình của lần chạy"):
        st.markdown(f"- Vốn ban đầu: {_money(c['initial_capital'])} · phí {ui.vnd(c['fee_per_side'])} mỗi chiều · "
                    f"thuế {ui.pct(c['pit_rate'] * 100, 2)} · trượt giá {c['slippage_ticks']} tick · "
                    f"phí ký quỹ {ui.vnd(c['monthly_collateral_fee'])}/tháng\n"
                    f"- Dùng SL/TP: {'có' if c['use_sl_tp'] else 'không'} · thoát: {c['exit_mode']} · "
                    f"cần {c['signal']['min_confirmations']}/4 chỉ báo xác nhận\n"
                    f"- SL = {c['risk']['sl_atr_mult']} × ATR · TP = {c['risk']['tp_atr_mult']} × ATR · "
                    f"rủi ro {c['risk']['risk_pct']}% vốn mỗi lệnh · tối đa {c['risk']['contract_cap']} hợp đồng")


def render():
    ui.setup_page()
    d = ui.demo()
    ui.sidebar(d)
    start, end = M.period()
    ui.page_header(
        "Tín hiệu và backtest (module 6)",
        "Kết quả của module <b>[6] Trading signal support &amp; Backtesting</b>: tín hiệu BiLSTM 5 phút phải được "
        "<b>4 chỉ báo xác nhận</b> (RSI, MACD, SMA20/50, Ichimoku) và đi kèm <b>kế hoạch rủi ro</b> "
        "(Entry, Stop-loss, Take-profit, R/R).",
        chips=[(f"Giai đoạn: Val_Select {start:%d/%m/%Y}–{end:%d/%m/%Y}", "info"),
               ("Nguồn: động cơ module 6 chạy trực tiếp", "info"),
               ui.market_status(d)])
    st.warning(f"Trang này là **lớp tín hiệu (RQ5, Table VI của bài báo)**, khác chiến lược giao dịch của bước 5 "
               f"(RQ3, Table IV): bước 5 không dùng chốt lời, không dùng cắt lỗ và đánh giá trên tập Test đã khóa. "
               f"Module 6 chạy trên giai đoạn Val_Select {start:%d/%m/%Y}–{end:%d/%m/%Y} — đây là cửa sổ chọn mô "
               f"hình, nên kết quả **không phải kiểm tra độc lập**.")
    rules = _rule_pick()
    _rule_note(rules)
    try:
        _signals_block(rules)
        _backtest_block(rules)
        _replication_block()
        _config_block(rules)
    except Exception:  # noqa: BLE001
        st.error("Chưa đọc được kết quả module 6. Vui lòng tải lại trang.")
    ui.footer()
