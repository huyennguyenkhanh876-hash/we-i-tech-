"""Trang "Thử với dữ liệu của bạn": upload một file CSV nến 5 phút VN30 + VN30F1M, nhận dự báo và tín hiệu."""
from __future__ import annotations

import copy
import io
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from vn30.m2_6_web_demo import engine as E
from vn30.m2_6_web_demo import ui

COLS = ["timestamp", "vn30_open", "vn30_high", "vn30_low", "vn30_close", "vn30_volume",
        "f1m_open", "f1m_high", "f1m_low", "f1m_close", "f1m_volume"]
MIN_ROWS = 100


def sample_csv(d: E.Demo, n_days: int = 3) -> bytes:
    days = d.spot["day"].drop_duplicates().tail(n_days)
    s = d.spot[d.spot["day"].isin(days)]
    f = d.fut[d.fut["day"].isin(days)]
    m = s.merge(f, on="Date", how="left", suffixes=("_s", "_f"))
    out = pd.DataFrame({"timestamp": m["Date"].dt.strftime("%Y-%m-%d %H:%M:%S"),
                        "vn30_open": m["Open_s"], "vn30_high": m["High_s"], "vn30_low": m["Low_s"],
                        "vn30_close": m["Close_s"], "vn30_volume": m["Volume_s"],
                        "f1m_open": m["Open_f"], "f1m_high": m["High_f"], "f1m_low": m["Low_f"],
                        "f1m_close": m["Close_f"], "f1m_volume": m["Volume_f"]})
    return out.to_csv(index=False).encode("utf-8")


def validate(df: pd.DataFrame) -> list[str]:
    errs = []
    miss = [c for c in COLS if c not in df.columns]
    if miss:
        return [f"Thiếu cột: {', '.join(miss)}. Tải file mẫu để xem đúng định dạng."]
    ts = pd.to_datetime(df["timestamp"], errors="coerce")
    bad = ts.isna()
    if bad.any():
        errs.append(f"Cột timestamp không đọc được ở dòng {', '.join(map(str, (np.where(bad)[0][:5] + 2)))}.")
    if (ts.diff().dropna() <= pd.Timedelta(0)).any():
        errs.append("timestamp phải tăng dần và không trùng.")
    off = ts.dropna()[(ts.dropna().dt.minute % 5 != 0)]
    if len(off):
        errs.append(f"timestamp phải là thời điểm bắt đầu nến 5 phút (vd 09:15, 09:20); dòng lỗi đầu tiên: {off.iloc[0]}.")
    vn = [c for c in COLS[1:6]]
    for c in vn:
        if pd.to_numeric(df[c], errors="coerce").isna().any():
            errs.append(f"Cột {c} có ô trống hoặc không phải số.")
            break
    if len(df) < MIN_ROWS:
        errs.append(f"Cần ít nhất {MIN_ROWS} nến (khoảng 2 phiên) để đủ dữ liệu khởi động cho chỉ báo; file có {len(df)}.")
    return errs


def predict_upload(d: E.Demo, df: pd.DataFrame) -> pd.DataFrame:
    ts = pd.to_datetime(df["timestamp"])
    spot = pd.DataFrame({"Date": ts, "Open": df["vn30_open"], "High": df["vn30_high"], "Low": df["vn30_low"],
                         "Close": df["vn30_close"], "Volume": df["vn30_volume"]})
    fut = pd.DataFrame({"Date": ts, "Open": df["f1m_open"], "High": df["f1m_high"], "Low": df["f1m_low"],
                        "Close": df["f1m_close"], "Volume": df["f1m_volume"], "OpenInterest": np.nan})
    fut = fut.dropna(subset=["Close"])
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        spot.to_csv(tmp / "spot.csv", index=False)
        fut.to_csv(tmp / "fut.csv", index=False)
        cfg = copy.deepcopy(d.cfg)
        cfg["data"] = {**cfg["data"], "prices": "spot.csv", "futures": "fut.csv"}
        sub = E.load_demo(live=False, data_dir=tmp, cfg=cfg, show_from=None)
    return sub.table


def render():
    ui.setup_page()
    d = ui.demo()
    ui.sidebar(d)
    ui.page_header(
        "Thử với dữ liệu của bạn",
        "Tải lên một file CSV nến 5 phút gồm cả VN30 và VN30F1M; app chạy đúng mô hình và quy tắc tín hiệu của "
        "nghiên cứu trên dữ liệu đó. File chỉ được xử lý trong phiên làm việc này.",
        chips=[(f"Tối thiểu {MIN_ROWS} nến", "info"), ("Định dạng: CSV · UTF-8 · dấu phẩy", "info"),
               ("Không lưu file lên máy chủ", "info")])
    c1, c2 = st.columns(2)
    c1.download_button("Tải file mẫu (3 phiên gần nhất)", sample_csv(d), "vn30_mau.csv", "text/csv",
                       use_container_width=True)
    use_sample = c2.button("Dùng dữ liệu mẫu", use_container_width=True)
    with st.expander("Định dạng file"):
        st.code("timestamp     thời điểm BẮT ĐẦU nến, giờ Việt Nam, vd 2026-12-04 09:15:00\n"
                "vn30_open, vn30_high, vn30_low, vn30_close, vn30_volume\n"
                "f1m_open,  f1m_high,  f1m_low,  f1m_close,  f1m_volume   (để trống nếu không có nến phái sinh)",
                language=None)
        st.caption(f"Tối thiểu {MIN_ROWS} nến. File chỉ được xử lý trong phiên làm việc này, không được lưu lại.")
    up = st.file_uploader("Chọn file CSV", type=["csv"])
    raw = None
    if up is not None:
        raw = up.getvalue()
    elif use_sample or st.session_state.get("use_sample"):
        st.session_state["use_sample"] = True
        raw = sample_csv(d)
    if raw is None:
        st.info("Chưa có file nào được chọn. Hãy tải file CSV của bạn lên, hoặc bấm “Dùng dữ liệu mẫu” để xem "
                "cách app hoạt động.")
        ui.footer()
        return
    try:
        df = pd.read_csv(io.BytesIO(raw))
    except Exception:  # noqa: BLE001
        st.error("Không đọc được file. Hãy lưu file dưới dạng CSV (UTF-8, dấu phẩy ngăn cách).")
        ui.footer()
        return
    errs = validate(df)
    if errs:
        for e in errs:
            st.error(e)
        ui.footer()
        return
    with st.spinner("Đang tính đặc trưng và dự báo…"):
        try:
            res = predict_upload(d, df)
        except Exception:  # noqa: BLE001
            st.error("Không xử lý được dữ liệu này. Hãy kiểm tra lại định dạng file rồi thử lại.")
            ui.footer()
            return
    if res.empty:
        st.info("File hợp lệ nhưng chưa đủ nến để dự báo sau khi khởi động chỉ báo. Hãy gửi thêm phiên dữ liệu.")
        ui.footer()
        return
    n_sig = int((res["signal"] != 0).sum())
    moved = res[res["actual_close"] != res["prev_close"]]
    hit = (np.sign(moved["pred_close"] - moved["prev_close"]) == np.sign(moved["actual_close"] - moved["prev_close"]))
    a, b, c = st.columns(3)
    a.metric("Số nến được dự báo", f"{len(res)}")
    b.metric("Đúng hướng VN30", f"{ui.pct(100 * hit.mean(), 1)}" if len(moved) else "–")
    c.metric("Tín hiệu MUA/BÁN", n_sig)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=res["Date"], y=res["actual_close"], name="VN30 thực tế", line=dict(color=ui.SLATE)))
    fig.add_trace(go.Scatter(x=res["Date"], y=res["pred_close"], name="Dự báo", line=dict(color=ui.TEAL, dash="dot")))
    fig.update_layout(height=340, margin=dict(l=10, r=10, t=10, b=10), legend=dict(orientation="h", y=-0.2))
    fig.update_xaxes(rangebreaks=[dict(bounds=[11.5, 13], pattern="hour"), dict(bounds=[15, 9], pattern="hour")])
    st.plotly_chart(ui.plotly_theme(fig), use_container_width=True)
    out = pd.DataFrame({"timestamp": res["Date"], "quyet_dinh_luc": res["dec_ts"],
                        "vn30_du_bao": res["pred_close"].round(3), "vn30_thuc_te": res["actual_close"],
                        "f1m_du_bao_bps": res["f_hat_bps"].round(3), "nguong_bps": res["threshold_bps"].round(3),
                        "tin_hieu": res["signal"].map({1: "MUA", -1: "BAN", 0: "DUNG_NGOAI"})})
    st.dataframe(out, hide_index=True, use_container_width=True)
    st.download_button("Tải kết quả CSV", out.to_csv(index=False).encode("utf-8"), "ket_qua_du_bao.csv", "text/csv")
    ui.footer()
