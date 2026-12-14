"""Trang "Hiệu năng mô hình": giúp người đọc tự đánh giá mô hình có đáng tin không.

Giữ nguyên mọi số liệu đã lưu của bước 5 (không tính lại). Thứ tự trình bày: kết luận cho người đọc →
cách đọc từng chỉ số → khi nào nên tin / không nên → bằng chứng (biểu đồ, bảng) → module 5.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from vn30.m2_6_web_demo import analytics as A
from vn30.m2_6_web_demo import engine as E
from vn30.m2_6_web_demo import ui

MODEL_FULL = A.MODEL_LABELS["BiLSTM_full"]
MODEL_NAIVE = A.MODEL_LABELS["Naive"]


# ----------------------------------------------------------------------------- đọc số liệu đã lưu
@st.cache_data(show_spinner=False)
def _metrics() -> pd.DataFrame:
    return A.metrics_table()


@st.cache_data(show_spinner=False)
def _fit() -> pd.DataFrame:
    return A.test_fit()


@st.cache_data(show_spinner=False)
def _f1m_da() -> pd.DataFrame:
    return E.read_csv(E.RUN / "du_bao_F1M.csv")


@st.cache_data(show_spinner=False)
def _benchmarks() -> pd.DataFrame:
    return ui.paper_tables()["benchmarks"]


def _row(df: pd.DataFrame, model: str) -> pd.Series | None:
    hit = df[(df["Mô hình"] == model) & df["Đoạn"].astype(str).str.startswith("Test")]
    return None if hit.empty else hit.iloc[0]


def _strategy_row() -> pd.Series | None:
    """Dòng Test của chiến lược AI trong bảng backtest đã lưu (cùng nguồn với trang Hiệu quả)."""
    try:
        b = _benchmarks()
        hit = b[(b["segment"] == "Test") & b["strategy"].astype(str).str.startswith("BiLSTM")]
        return None if hit.empty else hit.iloc[0]
    except Exception:  # noqa: BLE001
        return None


# ----------------------------------------------------------------------------- biểu đồ
def _daily(fit: pd.DataFrame) -> pd.DataFrame:
    """Gộp 5.900 nến thành một điểm/ngày: đóng cửa cuối ngày của cả hai chuỗi."""
    day = fit["Date"].dt.normalize()
    return (fit.groupby(day).agg(actual_close=("actual_close", "last"), pred_close=("pred_close", "last"))
            .reset_index().rename(columns={"Date": "Ngày"}))


def _plot_daily(daily: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=daily["Ngày"], y=daily["actual_close"], name="Giá thực tế",
                             line=dict(color=ui.SLATE, width=2)))
    fig.add_trace(go.Scatter(x=daily["Ngày"], y=daily["pred_close"], name="Dự báo (5 phút tới)",
                             line=dict(color=ui.TEAL, width=2)))
    fig.update_layout(height=340, margin=dict(l=10, r=10, t=30, b=10), yaxis_title="Điểm chỉ số VN30",
                      title="Đóng cửa cuối ngày trên đoạn Test", legend=dict(orientation="h", y=-0.2))
    return ui.plotly_theme(fig)


def _plot_session(fit: pd.DataFrame, day: pd.Timestamp) -> go.Figure:
    s = fit[fit["Date"].dt.normalize() == day]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=s["Date"], y=s["actual_close"], name="Giá thực tế",
                             line=dict(color=ui.SLATE, width=2)))
    fig.add_trace(go.Scatter(x=s["Date"], y=s["pred_close"], name="Dự báo (5 phút tới)",
                             line=dict(color=ui.TEAL, width=2)))
    fig.update_layout(height=340, margin=dict(l=10, r=10, t=30, b=10), yaxis_title="Điểm chỉ số VN30",
                      title=f"Nến 5 phút phiên {ui.dmy(day)}", legend=dict(orientation="h", y=-0.2))
    fig.update_xaxes(tickformat="%H:%M")
    return ui.plotly_theme(fig)


# ----------------------------------------------------------------------------- kết luận cho người đọc
def _verdict(full: pd.Series | None, strat: pd.Series | None) -> None:
    if full is None:
        st.caption("Chưa có dòng Test của mô hình trong bảng chỉ số đã lưu.")
        return
    da = float(full["Đúng hướng (%)"])
    above = da - 50.0
    pnl_txt = f"<b>{ui.money(float(strat['Net_PnL_VND']))}</b> qua {int(strat['Closed_Trades'])} lệnh" \
        if strat is not None else "chưa đọc được lãi/lỗ chiến lược"
    st.markdown(
        "<div class='vf-card vf-verdict'>"
        "<div class='vf-eyebrow'>Kết luận cho người đọc</div>"
        f"<div class='vf-verdict-text'>Mô hình đoán đúng hướng <b>{ui.num(da, 2)}%</b> số nến trên đoạn Test "
        f"06–12/2026 — hơn đoán mò (50%) khoảng <b>{ui.num(above, 2)} điểm phần trăm</b>, tức không nhiều. "
        f"Sau phí giao dịch, chiến lược lỗ {pnl_txt} → <b>nên xem để tham khảo, không nên đưa tiền thật "
        "cho mô hình giao dịch.</b></div>"
        "</div>", unsafe_allow_html=True)


# ----------------------------------------------------------------------------- đọc các chỉ số
def _ind_row(name: str, value: str, desc: str) -> str:
    return ("<div class='vf-ind-row'>"
            f"<div class='vf-ind-head'><span class='vf-ind-name'>{ui.esc(name)}</span>"
            f"<span class='vf-ind-value'>{ui.esc(value)}</span></div>"
            f"<div class='vf-ind-desc'>{ui.esc(desc)}</div></div>")


def _reading(df: pd.DataFrame, full: pd.Series | None, naive: pd.Series | None,
             strat: pd.Series | None, f1m_da: float) -> None:
    st.subheader("Đọc các chỉ số này thế nào")
    if full is None:
        st.info("Bảng chỉ số đã lưu chưa có dòng Test của mô hình, nên chưa hiện được phần đọc chỉ số.")
        return
    mae = float(full["MAE"])
    mae_naive = float(naive["MAE"]) if naive is not None else float("nan")
    cut = (1 - mae / mae_naive) * 100 if np.isfinite(mae_naive) and mae_naive else float("nan")
    mae_cmp = (f"Naive (đoán bằng giá hiện tại) là {ui.num(mae_naive, 4)} điểm — mô hình chỉ giảm "
               f"{ui.pct(cut, 2)} so với cách đoán đơn giản nhất."
               if np.isfinite(cut) else "Càng thấp càng tốt.")
    r2 = float(full["R2"])
    da = float(full["Đúng hướng (%)"])
    f1m_txt = ("chưa đọc được chỉ số VN30F1M" if not np.isfinite(f1m_da)
               else f"trên hợp đồng VN30F1M chỉ {ui.num(f1m_da, 2)}%")
    rows = [
        _ind_row("MAE (điểm)", ui.num(mae, 4),
                 f"Sai số tuyệt đối trung bình mỗi dự báo, tính bằng điểm VN30. {mae_cmp}"),
        _ind_row("RMSE (điểm)", ui.num(float(full["RMSE"]), 4),
                 "Căn bậc hai sai số bình phương trung bình; phạt nặng các lần lệch lớn nên luôn lớn hơn MAE. "
                 + (f"Naive là {ui.num(float(naive['RMSE']), 4)} điểm — chênh lệch cũng rất nhỏ."
                    if naive is not None else "")),
        _ind_row("MAPE (%)", ui.num(float(full["MAPE (%)"]), 4),
                 "Sai số tuyệt đối trung bình theo phần trăm giá; dễ so giữa các mức giá. "
                 + (f"Naive là {ui.num(float(naive['MAPE (%)']), 4)}%."
                    if naive is not None else "")),
        _ind_row("R²", ui.num(r2, 4),
                 "Phần biến động lợi suất 5 phút mô hình giải thích được: 0 = không hơn gì đoán giá không đổi, "
                 "1 = hoàn hảo. Mức này chỉ giải thích được khoảng "
                 f"{ui.num(r2 * 100, 1)}% biến động — rất nhỏ."),
        _ind_row("Đúng hướng (%)", ui.num(da, 2),
                 f"Tỷ lệ nến đoán đúng chiều tăng/giảm; đoán ngẫu nhiên là 50%, mô hình hơn khoảng "
                 f"{ui.num(da - 50.0, 2)} điểm phần trăm. Tuy nhiên {f1m_txt} — chính hợp đồng mới là thứ "
                 "chiến lược giao dịch."),
        _ind_row("Sharpe (ngày)", ui.num(float(strat["Daily_Sharpe"]), 4) if strat is not None else "–",
                 "Lợi nhuận trên mỗi đơn vị rủi ro theo ngày so với mốc 0 (không giao dịch); số âm nghĩa là "
                 "chịu rủi ro mà vẫn lỗ, chỉ số dương mới là có lãi điều chỉnh rủi ro."),
        _ind_row("Max drawdown (%)", ui.num(float(strat["Max_Drawdown_pct"]), 4) if strat is not None else "–",
                 "Mức sụt giảm lớn nhất của vốn tính từ đỉnh trong đoạn Test; mốc đứng ngoài là 0% và càng gần 0 "
                 "càng an toàn. Mức âm cho thấy có lúc tài khoản giảm so với đỉnh."),
    ]
    ui.card("".join(rows))
    st.caption("Tất cả chỉ số đọc từ kết quả đã lưu của bước 5 (đoạn Test 01/06–04/12/2026); không chạy lại mô hình.")


# ----------------------------------------------------------------------------- khi nào nên tin
def _trust(strat: pd.Series | None) -> None:
    st.subheader("Khi nào nên tin / khi nào không nên")
    if strat is not None:
        hold = int(strat["HOLD_Signals"])
        total = int(strat["HOLD_Signals"] + strat["BUY_Signals"] + strat["SELL_Signals"])
        trades = int(strat["Closed_Trades"])
        stand_out = (f"mô hình hầu như đứng ngoài ({ui.num(hold)}/{ui.num(total)} nến là ĐỨNG NGOÀI, "
                     f"chỉ {trades} lệnh) và đã lỗ sau phí nên chỉ để tham khảo")
    else:
        stand_out = "mô hình hầu như đứng ngoài và chưa có bằng chứng lợi nhuận sau phí"
    st.markdown(
        "<div class='vf-card vf-trust'><ul class='vf-honest'>"
        "<li><b>Nên tin khi:</b> bạn chỉ dùng trong giai đoạn đã kiểm định (06–12/2026), hiểu đây là kết quả "
        "nghiên cứu, không phải khuyến nghị đầu tư, và chỉ xem như một tín hiệu tham khảo.</li>"
        "<li><b>Không nên tin khi:</b> dữ liệu ra ngoài giai đoạn kiểm định — chưa có bằng chứng mô hình còn "
        "đúng; hoặc khi chi phí thực tế (phí, thuế, trượt giá) chưa được xác minh trên tài khoản thật.</li>"
        f"<li><b>Đừng coi là tín hiệu mạnh:</b> {ui.esc(stand_out)}.</li>"
        "</ul></div>", unsafe_allow_html=True)


# ----------------------------------------------------------------------------- so với Naive
def _vs_naive(df: pd.DataFrame) -> None:
    full, naive = _row(df, MODEL_FULL), _row(df, MODEL_NAIVE)
    if full is None or naive is None:
        st.caption("Chưa đủ hai dòng Test để so với Naive.")
        return
    mae_full, mae_naive = float(full["MAE"]), float(naive["MAE"])
    cut = (1 - mae_full / mae_naive) * 100 if mae_naive else float("nan")
    da_full, da_naive = float(full["Đúng hướng (%)"]), float(naive["Đúng hướng (%)"])
    c1, c2 = st.columns(2)
    c1.metric("MAE so với Naive", ui.pct(cut, 2, sign=True) if cut > 0 else ui.pct(cut, 2),
              help="Naive là mô hình đơn giản nhất: đoán giá nến sau bằng giá nến trước. "
                   "Số dương nghĩa là mô hình sai ít hơn Naive.")
    if np.isfinite(da_naive):
        c2.metric("Đúng hướng so với Naive", ui.num(da_full - da_naive, 2) + " điểm %",
                  help="Chênh lệch tỷ lệ đoán đúng chiều, tính bằng điểm phần trăm.")
    else:
        c2.metric("Đúng hướng so với 50%", ui.num(da_full - 50.0, 2) + " điểm %",
                  help="Naive dự báo lợi suất bằng 0 nên không có chiều để chấm điểm; "
                       "mốc so sánh hợp lý là đoán ngẫu nhiên 50%.")
    st.caption(f"Trên đoạn Test: MAE {ui.num(mae_full, 4)} điểm so với {ui.num(mae_naive, 4)} điểm của Naive"
               + (f" (giảm {ui.pct(cut, 2)})." if cut > 0 else f" (không giảm).")
               + (f" Naive không có chỉ số đúng hướng vì luôn dự báo lợi suất bằng 0."
                  if not np.isfinite(da_naive) else ""))


def _expert_block() -> None:
    if not ui.expert():
        return
    with st.expander("Bảng chỉ số đầy đủ của bước 5", expanded=False):
        pt = ui.paper_tables()
        st.dataframe(pt["spot_metrics"].round(4), hide_index=True, use_container_width=True)
        st.caption("Nguồn: results/5_giao_dich_f1m/run_a819f54161/du_bao_chi_so_theo_doan.csv")
        f1m = pt["f1m_da"][["segment", "F1M_DA_pct", "F1M_R2_return", "n"]]
        st.dataframe(f1m.round(4), hide_index=True, use_container_width=True)
        st.caption("Cùng mô hình nhưng dự báo trên hợp đồng tương lai VN30F1M: F1M_DA_pct là tỷ lệ đúng hướng, "
                   "F1M_R2_return là R² của lợi suất. Nguồn: results/5_giao_dich_f1m/run_a819f54161/du_bao_F1M.csv")


# ----------------------------------------------------------------------------- module 5: ba khung
M5_DIR = E.ROOT / "models" / "v12"
M5_MARKETS = {"spot": "VN30", "futures": "VN30F1M"}
M5_META_KEYS = ("model_family", "horizon_minutes", "lookback", "n_features", "status", "evaluation", "engine")


@st.cache_data(show_spinner=False)
def _m5_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Chỉ số và meta của ba mô hình đa khung, đọc từ models/v12/<khung>/ (tự quét mọi h*)."""
    frames, metas = [], []
    for folder in sorted(M5_DIR.glob("h*")):
        f_metrics, f_meta = folder / "metrics.csv", folder / "meta.json"
        if f_metrics.exists():
            frames.append(pd.read_csv(f_metrics, encoding="utf-8-sig"))
        if f_meta.exists():
            metas.append(json.loads(f_meta.read_text(encoding="utf-8")))
    if not frames:
        raise FileNotFoundError(f"không có metrics.csv trong {M5_DIR}")
    m = pd.concat(frames, ignore_index=True).sort_values(["horizon_minutes", "market"]).reset_index(drop=True)
    label = m["model"].astype(str) + " · " + m["horizon_minutes"].astype(int).astype(str) + " phút"
    table = pd.DataFrame({
        "Khung": label,
        "Thị trường": m["market"].astype(str).map(lambda s: M5_MARKETS.get(s, s)),
        "n": m["n"].astype(int),
        "Đúng hướng (%)": m["direction_accuracy"].astype(float) * 100,
        "MAE giá (điểm)": m["mae_price"].astype(float),
        "MAPE (%)": m["mape_price_pct"].astype(float),
        "R²": m["r2_return"].astype(float),
        "Giai đoạn": m["evaluation"].astype(str),
    })
    spot = table[table["Thị trường"] == "VN30"].reset_index(drop=True)
    cards = pd.DataFrame({"Khung": spot["Khung"], "DA": spot["Đúng hướng (%)"], "MAE": spot["MAE giá (điểm)"]})
    meta = pd.DataFrame([{k: d.get(k) for k in M5_META_KEYS} for d in metas])
    if not meta.empty:
        meta = meta.sort_values("horizon_minutes").reset_index(drop=True)
    return table, cards, meta


def _module5_block() -> None:
    try:
        table, cards, meta = _m5_data()
    except Exception:  # noqa: BLE001
        st.error("Chưa đọc được số liệu ba mô hình đa khung của module 5 (models/v12).")
        return

    st.subheader("Ba mô hình đa khung (module 5)")
    st.markdown(
        "Đây là ba mô hình **khác kiến trúc** cho ba khung dự báo 5 / 30 / 60 phút, không phải cùng một mô hình "
        "chạy ba khung. Chúng được đánh giá trên giai đoạn khác nhau (Val_Select so với Historical Test), nên "
        "không so trực tiếp như cùng một đoạn Test."
    )

    if not cards.empty:
        cols = st.columns(len(cards))
        for col, r in zip(cols, cards.itertuples(index=False)):
            with col:
                st.metric(r.Khung, ui.pct(r.DA, 2),
                          help="Tỷ lệ nến mô hình đoán đúng chiều tăng hay giảm trên chỉ số VN30 (spot) ở khung "
                               "này. 50% là mức của đoán ngẫu nhiên.")
                st.caption(f"MAE giá {ui.num(r.MAE, 4)} điểm")

    st.dataframe(table.round(4), hide_index=True, use_container_width=True)
    st.caption("Số liệu do nhóm xuất từ mục [5] Module dự báo chỉ số VN30 (gói deployment), trạng thái khóa "
               "PASS_VAL; tệp: models/v12/<khung>/metrics.csv. Đây KHÔNG phải mô hình bước 5 của bài báo — mô "
               "hình bước 5 nằm ở bảng phía trên. Cột R² ở bảng này là R² của lợi suất, không phải của mức giá, "
               "nên có thể âm.")

    if ui.expert() and not meta.empty:
        with st.expander("Chi tiết gói mô hình", expanded=False):
            st.dataframe(meta.round(4), hide_index=True, use_container_width=True)
            st.caption("Đọc từ models/v12/<khung>/meta.json của gói deployment.")


# ----------------------------------------------------------------------------- bằng chứng
def _evidence(df: pd.DataFrame) -> None:
    st.subheader("Bằng chứng: thực tế so với dự báo")
    try:
        fit = _fit()
        if fit.empty:
            st.info("Chưa có chuỗi dự báo từng nến của đoạn Test nên chưa vẽ được biểu đồ.")
        else:
            daily = _daily(fit)
            view = st.radio("Cách xem", ["Theo ngày", "Một phiên"], horizontal=True, key="perf_fit_view",
                            help="Gộp 5.900 nến theo ngày cho nhẹ, hoặc xem từng nến trong một phiên.")
            if view == "Một phiên":
                days = daily["Ngày"].tolist()
                pick = st.selectbox("Chọn phiên", days, index=len(days) - 1, format_func=ui.dmy, key="perf_fit_day")
                st.plotly_chart(_plot_session(fit, pick), use_container_width=True)
            else:
                st.plotly_chart(_plot_daily(daily), use_container_width=True)
            st.caption("Đường dự báo bám sát giá vì mỗi dự báo chỉ cho 5 phút tới: nhìn bằng mắt gần như không "
                       "thấy khác biệt. Vì vậy phải nhìn MAE, RMSE và R² ở trên mới biết mô hình hơn Naive bao nhiêu.")
    except Exception:  # noqa: BLE001
        st.error("Chưa vẽ được biểu đồ thực tế so với dự báo. Vui lòng tải lại trang.")

    st.subheader("Bảng so sánh và sai số theo từng đoạn")
    st.dataframe(df.rename(columns={"R2": "R²"}).round(4), hide_index=True, use_container_width=True)
    st.caption("Các đoạn Val dùng để chọn tham số và ngưỡng; đoạn Test chỉ chạy một lần. R² chỉ tính được cho mô "
               "hình có dự báo từng seed đã lưu (Naive = 0 theo định nghĩa), nên ô của BiLSTM (bộ đặc trưng chọn) "
               "để trống.")

    st.markdown("**So với Naive (đoán bằng giá hiện tại)**")
    _vs_naive(df)


def render():
    ui.setup_page()
    d = ui.demo()
    ui.sidebar(d)

    ui.page_header(
        "Hiệu năng mô hình",
        "Trang giúp bạn tự đánh giá mô hình có đáng tin không, dựa trên các chỉ số đã lưu của bước 5 trên đoạn "
        "Test 06–12/2026, kèm so sánh với mô hình đơn giản nhất (Naive) và ba mô hình đa khung của module 5.",
        chips=[(f"Nến 5 phút mới nhất: {ui.hhmm(d.last_bar)} · {ui.dmy(d.last_bar)}", "info"),
               ("Nguồn: results/5_giao_dich_f1m", "info"),
               ui.market_status(d)])

    try:
        df = _metrics()
    except Exception:  # noqa: BLE001
        st.error("Chưa đọc được bảng chỉ số đã lưu của mô hình. Vui lòng tải lại trang.")
        ui.footer()
        return

    full, naive = _row(df, MODEL_FULL), _row(df, MODEL_NAIVE)
    strat = _strategy_row()
    try:
        f1m = _f1m_da()
        hit = f1m[f1m["segment"] == "Test"]
        f1m_da = float(hit["F1M_DA_pct"].iloc[0]) if not hit.empty else float("nan")
    except Exception:  # noqa: BLE001
        f1m_da = float("nan")

    _verdict(full, strat)
    _reading(df, full, naive, strat, f1m_da)
    _trust(strat)
    _evidence(df)

    _expert_block()

    try:
        c1, c2 = st.columns(2)
        c1.page_link("ve-mo-hinh", label="Cách nhóm kiểm tra một cải thiện là thật", icon=":material/fact_check:")
        c2.page_link("hieu-qua", label="Hiệu quả chiến lược sau phí", icon=":material/savings:")
    except Exception:  # noqa: BLE001
        st.caption("Xem thêm: trang Về mô hình và trang Hiệu quả chiến lược.")

    _module5_block()
    ui.footer()
