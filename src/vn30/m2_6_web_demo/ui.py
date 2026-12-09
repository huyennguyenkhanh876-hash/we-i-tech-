"""Phần dùng chung của giao diện Streamlit: nạp dữ liệu (cache), sidebar, định dạng số, thẻ, chú giải thuật ngữ."""
from __future__ import annotations

import html
import math

import numpy as np
import pandas as pd
import streamlit as st

from vn30.m2_6_web_demo import engine as E

TZ = "Asia/Ho_Chi_Minh"
UP, DOWN, FLAT = "#15803D", "#B91C1C", "#6B7280"
DISCLAIMER = ("Kết quả nghiên cứu, không phải khuyến nghị đầu tư. "
              "Sau phí giao dịch, chiến lược của mô hình chưa tạo ra lợi nhuận trên giai đoạn kiểm định.")

GLOSSARY = {
    "Long": "Mua hợp đồng tương lai, đặt cược giá sẽ tăng.",
    "Short": "Bán hợp đồng tương lai, đặt cược giá sẽ giảm.",
    "Đứng ngoài": "Không mở vị thế vì lợi nhuận kỳ vọng không đủ bù phí.",
    "VN30F1M": "Hợp đồng tương lai chỉ số VN30 đáo hạn gần nhất.",
    "basis": "Chênh lệch giữa giá VN30F1M và chỉ số VN30.",
    "bps": "1 bps = 0,01%.",
    "round-trip cost": "Tổng phí, thuế và trượt giá cho một lần mở và đóng vị thế.",
    "slippage": "Chênh lệch giữa giá mong muốn và giá khớp thực tế (ở đây: 1 bước giá = 0,1 điểm).",
    "directional accuracy": "Tỷ lệ nến mô hình đoán đúng chiều tăng hay giảm.",
    "Sharpe ratio": "Lợi nhuận trên mỗi đơn vị rủi ro (theo ngày); càng cao càng tốt.",
    "max drawdown": "Mức sụt giảm lớn nhất của tài khoản tính từ đỉnh.",
    "decision rule": "Một mô hình chỉ được coi là tốt hơn khi qua cả 3 điều kiện kiểm định chốt trước.",
}

CSS = """
<style>
.block-container {padding-top: 2.2rem; max-width: 1100px;}
.vf-card {border: 1px solid rgba(128,128,128,.25); border-radius: 14px; padding: 1rem 1.2rem; margin-bottom: .8rem;}
.vf-muted {color: rgba(128,128,128,1); font-size: .85rem;}
.vf-badge {display:inline-block; padding:.35rem .9rem; border-radius:10px; font-weight:600; font-size:1.6rem;}
.vf-pill {display:inline-block; padding:.15rem .6rem; border-radius:999px; font-size:.8rem; font-weight:600;}
.vf-bar {height:10px; border-radius:5px; background: rgba(128,128,128,.18); margin:.2rem 0 .6rem 0;}
.vf-bar > div {height:10px; border-radius:5px;}
.vf-row {display:flex; justify-content:space-between; font-size:.88rem;}
</style>
"""


# ----------------------------------------------------------------------------- dữ liệu
@st.cache_resource(show_spinner="Đang nạp mô hình và dữ liệu…")
def get_demo(version: str = "") -> E.Demo:
    return E.load_demo(live=True)


def demo() -> E.Demo:
    return get_demo(st.session_state.get("data_version", ""))


@st.cache_data(show_spinner=False)
def paper_tables():
    return E.paper_trading_tables()


def now_vn() -> pd.Timestamp:
    return pd.Timestamp.now(tz=TZ).tz_localize(None)


def market_open(ts: pd.Timestamp | None = None) -> bool:
    ts = ts or now_vn()
    hm = ts.strftime("%H:%M")
    return ts.dayofweek < 5 and E.MARKET_OPEN <= hm < E.MARKET_CLOSE


def is_live(d: E.Demo) -> bool:
    n = now_vn()
    return market_open(n) and d.last_bar.normalize() == n.normalize()


def update_data() -> tuple[bool, str]:
    """Tải nến mới từ DNSE vào data/live/. Lỗi mạng thì giữ dữ liệu cũ."""
    from vn30.m2_2_du_lieu.live import update_live
    try:
        info = update_live(E.ROOT / "data")
    except Exception as e:  # noqa: BLE001
        return False, f"Không cập nhật được từ DNSE ({type(e).__name__}). Đang dùng dữ liệu đã lưu."
    new = sum(v["nen_moi_lan_nay"] for v in info["chuoi"].values())
    st.session_state["data_version"] = info["cap_nhat_luc"]
    st.cache_resource.clear()
    return True, f"Đã cập nhật: thêm {new} nến mới." if new else "Dữ liệu đã mới nhất."


# ----------------------------------------------------------------------------- định dạng
def num(x, nd: int = 0) -> str:
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "–"
    s = f"{x:,.{nd}f}"
    return s.replace(",", "§").replace(".", ",").replace("§", ".")


def vnd(x) -> str:
    return f"{num(x)} đ"


def pct(x, nd: int = 2, sign: bool = False) -> str:
    if x is None or not np.isfinite(x):
        return "–"
    return (("+" if sign and x > 0 else "") + num(x, nd) + "%")


def hhmm(ts) -> str:
    return pd.Timestamp(ts).strftime("%H:%M")


def dmy(ts) -> str:
    return pd.Timestamp(ts).strftime("%d/%m/%Y")


def esc(s: str) -> str:
    return html.escape(str(s))


def action_of(signal: int, prior_pos: int) -> tuple[str, str, str]:
    """(nhãn, màu, mô tả ngắn) của quyết định."""
    if signal == 1:
        return ("MUA · Long", UP, "Mở hoặc giữ vị thế Long ở giá mở nến VN30F1M kế tiếp.")
    if signal == -1:
        return ("BÁN · Short", DOWN, "Mở hoặc giữ vị thế Short ở giá mở nến VN30F1M kế tiếp.")
    if prior_pos == 1:
        return ("GIỮ LONG", UP, "Không có tín hiệu mới; giữ vị thế Long đang có (đóng cuối phiên).")
    if prior_pos == -1:
        return ("GIỮ SHORT", DOWN, "Không có tín hiệu mới; giữ vị thế Short đang có (đóng cuối phiên).")
    return ("ĐỨNG NGOÀI", FLAT, "Biến động dự kiến quá nhỏ, chưa đủ bù phí mua bán.")


def bar(label: str, value: float, vmax: float, color: str, right: str) -> str:
    w = 0 if not np.isfinite(value) or vmax <= 0 else min(100, 100 * abs(value) / vmax)
    return (f"<div class='vf-row'><span>{esc(label)}</span><span>{esc(right)}</span></div>"
            f"<div class='vf-bar'><div style='width:{w:.0f}%; background:{color}'></div></div>")


def card(inner_html: str):
    st.markdown(f"<div class='vf-card'>{inner_html}</div>", unsafe_allow_html=True)


def pill(text: str, color: str) -> str:
    return (f"<span class='vf-pill' style='background:{color}22; color:{color}; "
            f"border:1px solid {color}55'>{esc(text)}</span>")


def term(t: str) -> str:
    """Thuật ngữ có tooltip (title) khi rê chuột."""
    tip = GLOSSARY.get(t, "")
    return f"<abbr title='{esc(tip)}' style='text-decoration: underline dotted'>{esc(t)}</abbr>" if tip else esc(t)


def expert() -> bool:
    return bool(st.session_state.get("expert", False))


# ----------------------------------------------------------------------------- khung trang
def setup_page():
    st.markdown(CSS, unsafe_allow_html=True)


def sidebar(d: E.Demo):
    with st.sidebar:
        st.markdown("### VN30Forecast AI")
        st.caption("Dự báo VN30 nến 5 phút và tín hiệu VN30F1M · Đề tài NCKH, nhóm WE, I-TECH INNOVATORS")
        st.toggle("Chế độ chuyên gia", key="expert",
                  help="Hiện thêm số liệu kỹ thuật: kiểm định thống kê, chi tiết chi phí, bảng đầy đủ.")
        st.divider()
        live = is_live(d)
        st.markdown(("🟢 **Đang giao dịch** · dữ liệu live" if live else "⚪ **Ngoài giờ** · chế độ phát lại"))
        st.caption(f"Nến mới nhất: {hhmm(d.last_bar)} {dmy(d.last_bar)}")
        if st.button("Tải nến mới từ DNSE", use_container_width=True):
            ok, msg = update_data()
            (st.success if ok else st.warning)(msg)
        st.divider()
        st.caption(DISCLAIMER)


def footer():
    st.divider()
    st.caption(DISCLAIMER + " Nguồn dữ liệu: HOSE/HNX qua DNSE. Mã nguồn và kết quả: repo của nhóm.")
