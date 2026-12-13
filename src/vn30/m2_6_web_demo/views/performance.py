"""Trang "Hiệu năng mô hình": mô hình dự báo tốt đến đâu, đo bằng số liệu đã lưu của bước 5."""
from __future__ import annotations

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


def _row(df: pd.DataFrame, model: str) -> pd.Series | None:
    hit = df[(df["Mô hình"] == model) & df["Đoạn"].astype(str).str.startswith("Test")]
    return None if hit.empty else hit.iloc[0]


# ----------------------------------------------------------------------------- biểu đồ
def _daily(fit: pd.DataFrame) -> pd.DataFrame:
    """Gộp 5.900 nến thành một điểm/ngày: đóng cửa cuối ngày của cả hai chuỗi."""
    day = fit["Date"].dt.normalize()
    return (fit.groupby(day).agg(actual_close=("actual_close", "last"), pred_close=("pred_close", "last"))
            .reset_index().rename(columns={"Date": "Ngày"}))


def _plot_daily(daily: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=daily["Ngày"], y=daily["actual_close"], name="Giá thực tế",
                             line=dict(color="#111827", width=2)))
    fig.add_trace(go.Scatter(x=daily["Ngày"], y=daily["pred_close"], name="Dự báo (5 phút tới)",
                             line=dict(color="#2563EB", width=2)))
    fig.update_layout(height=340, margin=dict(l=10, r=10, t=30, b=10), yaxis_title="Điểm chỉ số VN30",
                      title="Đóng cửa cuối ngày trên đoạn Test", legend=dict(orientation="h", y=-0.2))
    return fig


def _plot_session(fit: pd.DataFrame, day: pd.Timestamp) -> go.Figure:
    s = fit[fit["Date"].dt.normalize() == day]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=s["Date"], y=s["actual_close"], name="Giá thực tế",
                             line=dict(color="#111827", width=2)))
    fig.add_trace(go.Scatter(x=s["Date"], y=s["pred_close"], name="Dự báo (5 phút tới)",
                             line=dict(color="#2563EB", width=2)))
    fig.update_layout(height=340, margin=dict(l=10, r=10, t=30, b=10), yaxis_title="Điểm chỉ số VN30",
                      title=f"Nến 5 phút phiên {ui.dmy(day)}", legend=dict(orientation="h", y=-0.2))
    fig.update_xaxes(tickformat="%H:%M")
    return fig


# ----------------------------------------------------------------------------- các khối
def _cards(df: pd.DataFrame) -> None:
    r = _row(df, MODEL_FULL)
    if r is None:
        st.caption("Không tìm thấy dòng Test của mô hình trong bảng chỉ số đã lưu.")
        return
    c1, c2, c3 = st.columns(3)
    c1.metric("MAE (điểm)", ui.num(r["MAE"], 4),
              help="Sai số tuyệt đối trung bình, tính bằng điểm chỉ số VN30: mỗi dự báo lệch giá thực tế "
                   "trung bình chừng này điểm. Càng thấp càng tốt.")
    c2.metric("RMSE (điểm)", ui.num(r["RMSE"], 4),
              help="Căn bậc hai sai số bình phương trung bình, tính bằng điểm chỉ số. Phạt nặng các lần "
                   "dự báo lệch nhiều, nên luôn lớn hơn MAE.")
    c3.metric("MAPE (%)", ui.num(r["MAPE (%)"], 4),
              help="Sai số tuyệt đối trung bình tính theo phần trăm giá. Dễ so giữa các mức giá khác nhau.")
    c4, c5 = st.columns(2)
    c4.metric("R²", ui.num(r["R2"], 4),
              help="Phần biến động lợi suất 5 phút mà mô hình giải thích được trên đoạn Test. "
                   "0 = không hơn gì đoán giá không đổi; 1 = hoàn hảo.")
    c5.metric("Đúng hướng (%)", ui.num(r["Đúng hướng (%)"], 2),
              help="Tỷ lệ nến mô hình đoán đúng chiều tăng hay giảm. 50% là mức của đoán ngẫu nhiên.")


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


def _reading(full: pd.Series | None, cut: float, f1m_da: float) -> None:
    st.subheader("Đọc kết quả này thế nào")
    gap = "–" if full is None else ui.pct(cut, 2)
    f1m_txt = "–" if not np.isfinite(f1m_da) else ui.num(f1m_da, 2) + "%"
    da_txt = "–" if full is None else ui.num(float(full["Đúng hướng (%)"]), 2) + "%"
    st.markdown(
        f"- **Mức cải thiện so với Naive rất nhỏ:** MAE chỉ giảm {gap} trên đoạn Test, tức là mô hình hơn "
        "cách đoán đơn giản nhất đúng một chút, không phải một bước nhảy.\n"
        f"- **Đúng hướng trên chỉ số VN30 cao hơn hẳn trên hợp đồng tương lai:** {da_txt} số nến trên VN30, "
        f"nhưng chỉ {f1m_txt} khi dự báo VN30F1M — chính hợp đồng mới là thứ chiến lược giao dịch.\n"
        "- **Sau phí giao dịch, chiến lược chưa có lãi.** Lợi thế dự báo nhỏ hơn chi phí mỗi vòng mua bán; "
        "xem trang Hiệu quả chiến lược để thấy con số.")


def render():
    ui.setup_page()
    d = ui.demo()
    ui.sidebar(d)

    st.title("Hiệu năng mô hình")

    try:
        df = _metrics()
    except Exception as e:  # noqa: BLE001
        st.caption(f"Chưa đọc được bảng chỉ số đã lưu ({type(e).__name__}).")
        ui.footer()
        return

    full, naive = _row(df, MODEL_FULL), _row(df, MODEL_NAIVE)
    ok = full is not None and naive is not None
    cut = (1 - float(full["MAE"]) / float(naive["MAE"])) * 100 if ok else float("nan")
    if full is not None:
        st.markdown(
            f"Mô hình giảm sai số so với Naive **{ui.pct(cut, 2)}** và đoán đúng hướng "
            f"**{ui.num(float(full['Đúng hướng (%)']), 2)}%** số nến trên đoạn Test — nhưng lợi thế đó nhỏ hơn "
            "phí giao dịch. Chi tiết bên dưới.")
    else:
        st.caption("Chưa có dòng Test của mô hình trong bảng chỉ số đã lưu.")

    _cards(df)

    st.subheader("Thực tế so với dự báo")
    try:
        fit = _fit()
        if fit.empty:
            st.caption("Chưa có chuỗi dự báo từng nến của đoạn Test.")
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
    except Exception as e:  # noqa: BLE001
        st.caption(f"Chưa vẽ được biểu đồ thực tế so với dự báo ({type(e).__name__}).")

    st.subheader("Sai số theo từng đoạn")
    st.dataframe(df.rename(columns={"R2": "R²"}).round(4), hide_index=True, use_container_width=True)
    st.caption("Các đoạn Val dùng để chọn tham số và ngưỡng; đoạn Test chỉ chạy một lần. R² chỉ tính được cho mô "
               "hình có dự báo từng seed đã lưu (Naive = 0 theo định nghĩa), nên ô của BiLSTM (bộ đặc trưng chọn) "
               "để trống.")

    st.subheader("So với Naive")
    _vs_naive(df)

    _expert_block()

    try:
        f1m = _f1m_da()
        hit = f1m[f1m["segment"] == "Test"]
        f1m_da = float(hit["F1M_DA_pct"].iloc[0]) if not hit.empty else float("nan")
    except Exception:  # noqa: BLE001
        f1m_da = float("nan")
    _reading(full, cut, f1m_da)

    try:
        c1, c2 = st.columns(2)
        c1.page_link("ve-mo-hinh", label="Cách nhóm kiểm tra một cải thiện là thật", icon=":material/fact_check:")
        c2.page_link("hieu-qua", label="Hiệu quả chiến lược sau phí", icon=":material/savings:")
    except Exception:  # noqa: BLE001
        st.caption("Xem thêm: trang Về mô hình và trang Hiệu quả chiến lược.")
    ui.footer()
