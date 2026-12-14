"""Trang "Về mô hình": mô hình dự báo gì, so với gì, và điều gì thực sự giúp."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from vn30.m2_6_web_demo import engine as E
from vn30.m2_6_web_demo import ui

STEPS = ["Nến 5 phút VN30 + VN30F1M", "24 đặc trưng: giá, chỉ báo, phái sinh", "BiLSTM (trung bình 5 seed)",
         "Dự báo VN30 nến kế tiếp", "Quy đổi sang VN30F1M: f̂ = a + b·r̂", "So với ngưỡng chi phí",
         "MUA / BÁN / ĐỨNG NGOÀI"]


def _flow() -> str:
    chips = [f"<span style='display:inline-block; padding:.45rem .7rem; margin:.2rem; border-radius:10px; "
             f"background:#F1F5F9; border:1px solid #CBD5E1; font-size:.9rem'>{ui.esc(t)}</span>" for t in STEPS]
    return ("<div style='line-height:2.4'>" + f" <b style='color:{ui.TEAL}'>→</b> ".join(chips) + "</div>")


@st.cache_data(show_spinner=False)
def _tables():
    return E.markdown_tables()


def _find(tables: dict, prefix: str) -> pd.DataFrame | None:
    for k, v in tables.items():
        if k.startswith(prefix):
            return v
    return None


def render():
    ui.setup_page()
    d = ui.demo()
    ui.sidebar(d)
    ui.page_header(
        "Về mô hình",
        "Mô hình dự báo gì, so với gì, và điều gì thực sự giúp: kiến trúc, các nguồn thông tin được thử, và cách "
        "nhóm kiểm tra một cải thiện là thật.",
        chips=[("Khung dự báo: 5 phút", "info"), ("Nguồn: kết quả đã lưu của bước 5", "info"),
               ui.market_status(d)])
    st.success("**Thông điệp chính:** nguồn thông tin quan trọng hơn kiến trúc mô hình. Chỉ có dữ liệu hợp đồng "
               "tương lai VN30F1M giúp dự báo VN30 tốt hơn rõ rệt; mô hình phức tạp hơn, chỉ báo kỹ thuật và tin tức "
               "đều không giúp thêm.")
    st.markdown(_flow(), unsafe_allow_html=True)

    try:
        tables = _tables()
    except Exception:  # noqa: BLE001
        st.error("Chưa đọc được các bảng số liệu của mô hình. Vui lòng tải lại trang.")
        ui.footer()
        return
    abl = _find(tables, "2.")
    if abl is not None:
        st.subheader("Thêm từng nguồn thông tin một (ablation study)")
        mae = abl["MAE BiLSTM"].str.split("±").str[0].astype(float)
        names = ["Giá OHLCV", "+ Chỉ báo kỹ thuật", "+ Phái sinh VN30F1M", "+ Tin tức"]
        passed = abl["Kết luận"].str.contains("đạt cả ba", case=False)
        colors = [ui.UP if p else "#94A3B8" for p in passed]
        fig = go.Figure(go.Bar(x=names[:len(mae)], y=mae, marker_color=colors,
                               text=[f"{ui.num(v, 4)}" for v in mae], textposition="outside"))
        fig.add_hline(y=2.2881, line_dash="dot", annotation_text="Naive (đoán bằng giá hiện tại): 2,2881")
        fig.update_layout(height=320, margin=dict(l=10, r=10, t=20, b=10), yaxis_title="MAE (điểm VN30), càng thấp càng tốt",
                          yaxis_range=[2.1, 2.32])
        st.plotly_chart(ui.plotly_theme(fig), use_container_width=True)
        view = pd.DataFrame({"Bước": names[:len(abl)], "MAE": abl["MAE BiLSTM"], "Đúng hướng (%)": abl["DA (%)"],
                             "Δ MAE so với bước trước (%)": abl["Δ MAE so với bước trước (%)"],
                             "DM p": abl["DM p so với bước trước"], "Thắng walk-forward": abl["Thắng walk-forward"],
                             "Qua decision rule": ["Có" if p else ("—" if i == 0 else "Không")
                                                   for i, p in enumerate(passed)]})
        st.dataframe(view, hide_index=True, use_container_width=True)
        st.caption("Xanh: qua cả 3 điều kiện của decision rule. Số liệu Test 01/01–29/05/2026, 4.422 nến, trung bình 5 seed.")

    st.subheader("Cách nhóm kiểm tra một cải thiện là thật")
    c1, c2, c3 = st.columns(3)
    c1.markdown("**1. Sai số thấp hơn**  \nMAE trên tập Test thấp hơn mô hình so sánh.")
    c2.markdown("**2. Có ý nghĩa thống kê**  \nKiểm định Diebold–Mariano (Newey–West) cho p < 0,05.")
    c3.markdown("**3. Ổn định**  \nThắng ở đa số trong 4 giai đoạn walk-forward.")
    st.caption("Quy tắc, cách chia dữ liệu và lưới tham số được chốt trước; mỗi tập Test chỉ chạy một lần và ghi "
               "vào file khóa (TEST_LOCK), không thể chạy lại với thiết kế khác.")

    fig = go.Figure()
    spans = [("Train", "2023-01-03", "2025-07-01", "#93C5FD"), ("Validation", "2025-07-01", "2026-01-01", "#FCD34D"),
             ("Test dự báo (bước 1–4)", "2026-01-01", "2026-05-30", "#86EFAC"),
             ("Test giao dịch (bước 5)", "2026-06-01", "2026-12-05", "#F9A8D4")]
    for i, (n, a, b, col) in enumerate(spans):
        fig.add_trace(go.Bar(x=[(pd.Timestamp(b) - pd.Timestamp(a)).days * 86400000], base=[a], y=[n],
                             orientation="h", marker_color=col, name=n, showlegend=False,
                             hovertemplate=f"{n}: {ui.dmy(a)} → {ui.dmy(pd.Timestamp(b) - pd.Timedelta(days=1))}<extra></extra>"))
    fig.update_layout(height=220, margin=dict(l=10, r=10, t=10, b=10), xaxis_type="date",
                      yaxis=dict(autorange="reversed"))
    st.plotly_chart(ui.plotly_theme(fig), use_container_width=True)

    if ui.expert():
        t1, t3 = _find(tables, "1."), _find(tables, "3.")
        if t1 is not None:
            st.subheader("So sánh mô hình trên cùng đặc trưng giá")
            st.dataframe(t1, hide_index=True, use_container_width=True)
            st.caption("BiLSTM không tốt hơn LSTM (DM p = 0,42) hay LSTM cùng số tham số (p = 0,36).")
        if t3 is not None:
            st.subheader("Baseline học máy trên cùng đặc trưng")
            st.dataframe(t3, hide_index=True, use_container_width=True)
        pt = ui.paper_tables()
        st.subheader("Bước 5: dự báo trên Test giao dịch 06–12/2026")
        st.dataframe(pt["spot_metrics"].round(4), hide_index=True, use_container_width=True)
        st.dataframe(pt["dm"], hide_index=True, use_container_width=True)
        b = d.bundle
        st.json({"features": b["features"], "hp": b["hp"], "calibration": b["calibration"], "z": b["z"],
                 "fingerprint": b["fingerprint"]}, expanded=False)
    ui.footer()
