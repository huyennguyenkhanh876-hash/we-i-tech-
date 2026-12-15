"""Phần dùng chung của giao diện Streamlit: nạp dữ liệu (cache), sidebar, định dạng số, thẻ, chú giải thuật ngữ."""
from __future__ import annotations

import html
import math

import numpy as np
import pandas as pd
import streamlit as st

from vn30.m2_6_web_demo import engine as E

TZ = "Asia/Ho_Chi_Minh"
# Bảng màu "Option 3 – Premium Financial". Tăng/giảm KHÔNG bao giờ đứng một mình: mọi chỗ dùng
# UP/DOWN đều kèm nhãn chữ hoặc dấu +/- để người đọc không phụ thuộc vào màu.
SLATE, TEAL, PALE = "#1E293B", "#0F766E", "#D1FAE5"
BG, SURFACE, LINE, MUTED = "#F8FAFC", "#FFFFFF", "#E2E8F0", "#64748B"
UP, DOWN, FLAT = "#16A34A", "#DC2626", "#64748B"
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
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
:root{--vf-slate:#1E293B;--vf-teal:#0F766E;--vf-pale:#D1FAE5;--vf-bg:#F8FAFC;--vf-surface:#FFFFFF;
      --vf-line:#E2E8F0;--vf-muted:#64748B;--vf-up:#16A34A;--vf-down:#DC2626;
      --vf-font:'Inter',-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,'Helvetica Neue',Arial,
                'Noto Sans',sans-serif;}

/* ---------- font Inter, fallback system sans khi không có mạng ---------- */
html, body, .stApp, [data-testid="stAppViewContainer"], .stApp p, .stApp li, .stApp label,
.stApp button, .stApp input, .stApp textarea, .stApp select, .stApp table, .stApp th, .stApp td,
.stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp h5, .stApp h6,
.stApp [data-testid="stMarkdownContainer"], .stApp [data-testid="stWidgetLabel"],
.stApp [data-testid="stMetricLabel"], .stApp [data-testid="stMetricValue"],
.stApp [data-testid="stCaptionContainer"]{font-family:var(--vf-font) !important;}

/* ---------- khung trang ---------- */
.stApp{background:var(--vf-bg);color:var(--vf-slate);}
.block-container{padding-top:1.75rem;padding-bottom:2.6rem;max-width:1180px;}
h1,h2,h3,h4,h5{color:var(--vf-slate);letter-spacing:-.015em;}
.stApp h3{font-size:1.12rem !important;font-weight:700;line-height:1.3;margin:1.4rem 0 .55rem 0;
          padding-left:.62rem;border-left:3px solid var(--vf-teal);}

/* ---------- đầu trang dùng chung ---------- */
.vf-head{margin:0 0 1.1rem 0;}
.vf-head h1{font-size:2.05rem;line-height:1.16;font-weight:800;color:var(--vf-slate);letter-spacing:-.025em;
            margin:0 0 .4rem 0;}
.vf-sub{color:var(--vf-muted);font-size:.96rem;line-height:1.6;margin:0 0 .75rem 0;max-width:82ch;}
.vf-chips{display:flex;flex-wrap:wrap;gap:.4rem;}
.vf-chip{display:inline-flex;align-items:center;gap:.35rem;padding:.26rem .68rem;border-radius:999px;
         border:1px solid transparent;font-size:.78rem;font-weight:600;line-height:1.5;}
.vf-dot{width:.45rem;height:.45rem;border-radius:50%;display:inline-block;flex:0 0 auto;}

/* ---------- hệ thẻ ---------- */
.vf-card{background:var(--vf-surface);border:1px solid var(--vf-line);border-radius:16px;padding:1.05rem 1.2rem;
         margin-bottom:.9rem;box-shadow:0 1px 2px rgba(15,23,42,.04),0 10px 24px rgba(15,23,42,.035);}
.vf-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:.85rem;
         margin:.2rem 0 1.2rem 0;}
.vf-kpi{background:var(--vf-surface);border:1px solid var(--vf-line);border-radius:16px;padding:1rem 1.15rem;
        box-shadow:0 1px 2px rgba(15,23,42,.04),0 10px 24px rgba(15,23,42,.035);}
.vf-kpi .k-label{font-size:.7rem;font-weight:700;letter-spacing:.06em;text-transform:uppercase;
                 color:var(--vf-muted);line-height:1.35;}
.vf-kpi .k-value{font-size:2.05rem;font-weight:800;color:var(--vf-slate);font-variant-numeric:tabular-nums;
                 letter-spacing:-.02em;line-height:1.12;margin:.35rem 0 .3rem 0;}
.vf-kpi .k-delta{font-size:.85rem;font-weight:600;color:var(--vf-muted);}
.k-chip{display:inline-flex;align-items:center;gap:.28rem;padding:.17rem .58rem;border-radius:999px;
        font-size:.78rem;font-weight:700;line-height:1.5;}
.k-chip.up{background:var(--vf-pale);color:#166534;}
.k-chip.down{background:#FEE2E2;color:#B91C1C;}
.k-chip.flat{background:#F1F5F9;color:#475569;}
.vf-kpi .k-note{font-size:.72rem;color:var(--vf-muted);margin-top:.5rem;line-height:1.45;}

/* ---------- hero tín hiệu AI (trang Tổng quan) ---------- */
.vf-hero{background:var(--vf-surface);border:1px solid var(--vf-line);border-radius:18px;padding:1.15rem 1.25rem 1rem;
         box-shadow:0 1px 2px rgba(15,23,42,.04),0 10px 24px rgba(15,23,42,.035);margin-bottom:.9rem;}
.vf-eyebrow{font-size:.72rem;font-weight:700;letter-spacing:.06em;text-transform:uppercase;
            color:var(--vf-muted);line-height:1.4;}
.vf-badge-lg{display:inline-flex;align-items:center;gap:.55rem;padding:.48rem 1.1rem;border-radius:14px;
             font-weight:800;font-size:1.75rem;letter-spacing:-.015em;line-height:1.15;}
.vf-badge-lg .vf-dot{width:.65rem;height:.65rem;}
.vf-hero-desc{font-size:.92rem;color:#475569;line-height:1.55;margin:.45rem 0 .95rem 0;}
.vf-why{background:#F8FAFC;border:1px solid var(--vf-line);border-left:3px solid var(--vf-teal);
        border-radius:0 12px 12px 0;padding:.65rem .85rem;margin-top:.8rem;}
.vf-why-title{font-weight:700;font-size:.82rem;color:var(--vf-slate);}
.vf-why ul{margin:.25rem 0 0 1rem;padding:0;}
.vf-why li{font-size:.85rem;line-height:1.5;color:#334155;margin:.16rem 0;}
.vf-verdict{border-left:4px solid var(--vf-teal);}
.vf-verdict-text{font-size:1rem;line-height:1.6;color:var(--vf-slate);margin-top:.3rem;}
.vf-ind-row{padding:.62rem 0;border-bottom:1px solid var(--vf-line);}
.vf-ind-row:first-child{padding-top:.1rem;}
.vf-ind-row:last-child{border-bottom:none;padding-bottom:.1rem;}
.vf-ind-head{display:flex;justify-content:space-between;align-items:baseline;gap:1rem;}
.vf-ind-name{font-size:.84rem;font-weight:700;color:var(--vf-slate);}
.vf-ind-value{font-size:.95rem;font-weight:800;color:var(--vf-teal);font-variant-numeric:tabular-nums;}
.vf-ind-desc{font-size:.83rem;color:#475569;line-height:1.5;margin-top:.16rem;}
.vf-honest{margin:.1rem 0 .1rem 1.1rem;padding:0;}
.vf-honest li{font-size:.88rem;line-height:1.55;color:#334155;margin:.32rem 0;}

/* ---------- nhãn, thanh so sánh ---------- */
.vf-muted{color:var(--vf-muted);font-size:.85rem;}
.vf-badge{display:inline-block;padding:.35rem .9rem;border-radius:12px;font-weight:700;font-size:1.45rem;}
.vf-pill{display:inline-block;padding:.15rem .6rem;border-radius:999px;font-size:.78rem;font-weight:600;}
.vf-bar{height:9px;border-radius:5px;background:var(--vf-line);margin:.2rem 0 .65rem 0;overflow:hidden;}
.vf-bar > div{height:9px;border-radius:5px;}
.vf-row{display:flex;justify-content:space-between;gap:1rem;font-size:.86rem;color:var(--vf-slate);}
.vf-row span:first-child{color:#475569;}

/* ---------- tin tức gọn ---------- */
.vf-news-card{padding:.35rem .35rem;}
.vf-news-item{display:flex;gap:.65rem;padding:.62rem .75rem;border-bottom:1px solid var(--vf-line);}
.vf-news-item:last-child{border-bottom:none;}
.vf-news-head{display:flex;align-items:center;gap:.35rem;margin-bottom:.16rem;}
.vf-news-badge{display:inline-block;padding:.08rem .5rem;border-radius:999px;font-size:.68rem;font-weight:700;}
.vf-news-fresh{display:inline-block;padding:.08rem .45rem;border-radius:999px;font-size:.66rem;font-weight:700;
               background:var(--vf-pale);color:#0F766E;}
.vf-news-title{color:var(--vf-slate);font-weight:600;font-size:.9rem;line-height:1.45;text-decoration:none;
               display:-webkit-box;-webkit-line-clamp:2;-webkit-box-orient:vertical;overflow:hidden;}
.vf-news-title:hover{color:var(--vf-teal);text-decoration:underline;}
.vf-news-meta{font-size:.72rem;color:var(--vf-muted);margin-top:.2rem;display:flex;gap:.45rem;
              flex-wrap:wrap;align-items:center;}
.vf-news-meta a{color:var(--vf-teal);text-decoration:none;font-weight:600;}
.vf-news-meta a:hover{text-decoration:underline;}

/* ---------- thẻ khung đa thời hạn ---------- */
.vf-hcard{background:var(--vf-surface);border:1px solid var(--vf-line);border-radius:16px;padding:1rem 1.05rem;
          box-shadow:0 1px 2px rgba(15,23,42,.04),0 10px 24px rgba(15,23,42,.035);height:100%;}
.vf-hcard-top{display:flex;justify-content:space-between;align-items:center;gap:.4rem;margin-bottom:.35rem;}
.vf-hcard-name{font-size:.85rem;font-weight:700;color:var(--vf-slate);line-height:1.3;}
.vf-hcard-horizon{font-size:.68rem;font-weight:700;color:var(--vf-teal);background:var(--vf-pale);
                  padding:.12rem .5rem;border-radius:999px;white-space:nowrap;}
.vf-hcard-price{font-size:2rem;font-weight:800;letter-spacing:-.02em;color:var(--vf-slate);
                font-variant-numeric:tabular-nums;line-height:1.1;margin:.15rem 0 .4rem 0;}
.vf-hcard-chips{display:flex;flex-wrap:wrap;gap:.35rem;align-items:center;}
.vf-hcard-note{font-size:.72rem;color:var(--vf-muted);line-height:1.45;margin-top:.55rem;}

/* ---------- widget số liệu của Streamlit theo cùng hệ thẻ ---------- */
[data-testid="stMetric"]{background:var(--vf-surface);border:1px solid var(--vf-line);border-radius:16px;
                         padding:.95rem 1.05rem;box-shadow:0 1px 2px rgba(15,23,42,.04),
                         0 10px 24px rgba(15,23,42,.035);}
[data-testid="stMetricLabel"] p{font-size:.72rem;font-weight:700;letter-spacing:.04em;text-transform:uppercase;
                                color:var(--vf-muted);}
[data-testid="stMetricValue"]{font-size:1.85rem;font-weight:800;color:var(--vf-slate);
                              font-variant-numeric:tabular-nums;letter-spacing:-.02em;}
[data-testid="stMetricDelta"]{font-size:.82rem;font-weight:600;}
[data-testid="stDataFrame"]{border:1px solid var(--vf-line);border-radius:14px;overflow:hidden;
                            box-shadow:0 1px 2px rgba(15,23,42,.04);background:var(--vf-surface);}

/* ---------- điều khiển: bo góc, viền mảnh, phản hồi khi chọn ---------- */
[data-baseweb="select"] > div{border-radius:10px !important;border-color:var(--vf-line) !important;}
[data-baseweb="input"], [data-baseweb="base-input"]{border-radius:10px !important;}
.stButton > button, [data-testid="stDownloadButton"] > button,
button[data-testid="stBaseButton-secondary"]{border-radius:10px;border:1px solid var(--vf-line);font-weight:600;}
.stButton > button:hover, [data-testid="stDownloadButton"] > button:hover{border-color:var(--vf-teal);
  color:var(--vf-teal);}
button[data-testid="stBaseButton-primary"]{background:var(--vf-teal);border-color:var(--vf-teal);color:#FFFFFF;}
.stTabs [data-baseweb="tab-list"]{gap:.35rem;border-bottom:1px solid var(--vf-line);}
.stTabs [data-baseweb="tab"]{font-weight:600;}
.stTabs [aria-selected="true"]{color:var(--vf-teal) !important;}
[data-testid="stExpander"]{background:var(--vf-surface);border:1px solid var(--vf-line);border-radius:14px;
                           overflow:hidden;}
[data-testid="stFileUploader"] section{border-radius:12px;border:1.5px dashed #CBD5E1;background:var(--vf-surface);}
.stAlert{border-radius:12px;border:1px solid var(--vf-line);}

/* ---------- sidebar: nền slate, mục đang chọn tô teal ---------- */
section[data-testid="stSidebar"]{background:var(--vf-slate);border-right:1px solid #0F172A;}
section[data-testid="stSidebar"] [data-testid="stSidebarNav"] a,
section[data-testid="stSidebar"] [data-testid="stSidebarNav"] span,
section[data-testid="stSidebar"] [data-testid="stSidebarNav"] p{color:#E2E8F0 !important;}
section[data-testid="stSidebar"] [data-testid="stSidebarNav"] a{padding:.48rem .65rem;margin:.08rem .4rem;
  border-radius:10px;line-height:1.35;font-weight:500;}
section[data-testid="stSidebar"] [data-testid="stSidebarNav"] a:hover{background:rgba(255,255,255,.08) !important;}
section[data-testid="stSidebar"] [data-testid="stSidebarNav"] a[aria-current="page"]{
  background:var(--vf-teal) !important;border-radius:10px;box-shadow:0 2px 8px rgba(15,118,110,.35);}
section[data-testid="stSidebar"] [data-testid="stSidebarNav"] a[aria-current="page"] span{
  color:#FFFFFF !important;font-weight:600;}
section[data-testid="stSidebar"] [data-testid="stNavSectionHeader"]{color:#94A3B8 !important;font-size:.68rem;
  font-weight:700;letter-spacing:.09em;text-transform:uppercase;padding:0 .55rem;}
section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"],
section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] li{color:#E2E8F0;}
section[data-testid="stSidebar"] [data-testid="stCaptionContainer"],
section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p{color:#94A3B8 !important;}
section[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p{color:#E2E8F0;}
section[data-testid="stSidebar"] hr{border-color:#334155;margin:.7rem 0;}
section[data-testid="stSidebar"] button[data-testid="stBaseButton-secondary"]{background:rgba(255,255,255,.08);
  border:1px solid rgba(226,232,240,.28);color:#F8FAFC;}
section[data-testid="stSidebar"] button[data-testid="stBaseButton-secondary"]:hover{
  border-color:var(--vf-teal);color:#FFFFFF;}

/* ---------- khối thương hiệu trong sidebar ---------- */
.vf-brand{background:rgba(248,250,252,.06);border:1px solid rgba(226,232,240,.16);border-radius:14px;
          padding:.85rem 1rem;margin:0 0 1rem 0;}
.vf-brand-name{color:#FFFFFF;font-size:1.05rem;font-weight:700;letter-spacing:.01em;}
.vf-brand-sub{color:#94A3B8;font-size:.74rem;line-height:1.5;margin:.25rem 0 .6rem 0;}
.vf-status{display:inline-flex;align-items:center;gap:.4rem;padding:.22rem .6rem;border-radius:999px;
           font-size:.74rem;font-weight:700;}
.vf-status.live{background:rgba(209,250,229,.14);border:1px solid rgba(209,250,229,.32);color:#D1FAE5;}
.vf-status.idle{background:rgba(148,163,184,.16);border:1px solid rgba(148,163,184,.30);color:#E2E8F0;}

/* ---------- màn hình hẹp: một cột, không tràn ---------- */
@media (max-width:640px){
  .block-container{padding-left:.85rem;padding-right:.85rem;padding-top:1.2rem;}
  .vf-head h1{font-size:1.5rem;}
  .vf-sub{font-size:.9rem;}
  .vf-grid{grid-template-columns:1fr;}
  .vf-kpi .k-value{font-size:1.65rem;}
  .vf-hcard-price{font-size:1.7rem;}
  .vf-badge-lg{font-size:1.45rem;}
}
</style>
"""


# ----------------------------------------------------------------------------- dữ liệu
# Trạng thái dùng chung cho mọi người đang mở app (một tiến trình server): phiên bản dữ liệu và lần tải gần nhất.
import os
import threading
import time

_LOCK = threading.Lock()
_LIVE = {"version": "", "last_try": 0.0, "ok": None, "msg": "", "at": None}
FAKE_NOW = os.environ.get("VN30_DEMO_NOW")      # chỉ để thử chế độ live ngoài giờ, vd "2026-12-04 10:32"


@st.cache_resource(show_spinner="Đang nạp mô hình và dữ liệu…", max_entries=2)
def get_demo(version: str = "") -> E.Demo:
    until = pd.Timestamp(FAKE_NOW) if FAKE_NOW else None
    return E.load_demo(live=True, until=until)


def demo() -> E.Demo:
    maybe_update()
    return get_demo(_LIVE["version"])


@st.cache_data(show_spinner=False)
def paper_tables():
    return E.paper_trading_tables()


def now_vn() -> pd.Timestamp:
    return pd.Timestamp(FAKE_NOW) if FAKE_NOW else pd.Timestamp.now(tz=TZ).tz_localize(None)


def market_open(ts: pd.Timestamp | None = None) -> bool:
    ts = ts or now_vn()
    hm = ts.strftime("%H:%M")
    return ts.dayofweek < 5 and E.MARKET_OPEN <= hm < E.MARKET_CLOSE


def is_live(d: E.Demo) -> bool:
    n = now_vn()
    return market_open(n) and d.last_bar.normalize() == n.normalize()


def _last_trading_day(n: pd.Timestamp) -> pd.Timestamp:
    d = n.normalize()
    if n.dayofweek >= 5 or n.strftime("%H:%M") < "14:50":
        d -= pd.Timedelta(days=1)
    while d.dayofweek >= 5:
        d -= pd.Timedelta(days=1)
    return d


def data_stale(last_bar: pd.Timestamp) -> bool:
    """Có nến mới đáng lẽ đã đóng mà dữ liệu chưa có không."""
    n = now_vn()
    if market_open(n):
        return n - (last_bar + pd.Timedelta(minutes=5)) > pd.Timedelta(minutes=1)
    return last_bar.normalize() < _last_trading_day(n)


def maybe_update(force: bool = False) -> None:
    """Tự tải nến mới từ DNSE khi dữ liệu cũ (tối đa 1 lần/phút trong giờ giao dịch, 15 phút ngoài giờ)."""
    if FAKE_NOW:
        return
    # "Realtime": trong giờ giao dịch kiểm tra mỗi 15 giây. Chi phí mạng vẫn bị chặn bởi data_stale()
    # — chỉ gọi DNSE khi thật sự có nến mới đóng, nên không spam API.
    gap = 15 if market_open() else 900
    if not force and time.time() - _LIVE["last_try"] < gap:
        return
    try:
        last = get_demo(_LIVE["version"]).last_bar
    except Exception:  # noqa: BLE001
        return
    if not force and not data_stale(last):
        return
    if not _LOCK.acquire(blocking=False):
        return
    try:
        _LIVE["last_try"] = time.time()
        from vn30.m2_2_du_lieu.live import update_live
        try:
            info = update_live(E.ROOT / "data")
            new = sum(v["nen_moi_lan_nay"] for v in info["chuoi"].values())
            _LIVE.update(ok=True, at=now_vn(), msg=f"thêm {new} nến mới" if new else "đã mới nhất")
            if new:
                _LIVE["version"] = info["cap_nhat_luc"]
        except Exception as e:  # noqa: BLE001
            _LIVE.update(ok=False, at=now_vn(), msg=f"không kết nối được DNSE ({type(e).__name__})")
    finally:
        _LOCK.release()


def data_version() -> str:
    return _LIVE["version"]


def update_data() -> tuple[bool, str]:
    """Nút bấm tải nến mới ngay."""
    _LIVE["last_try"] = 0.0
    maybe_update(force=True)
    return bool(_LIVE["ok"]), ("Đã cập nhật: " if _LIVE["ok"] else "") + _LIVE["msg"]


def live_status() -> str:
    if FAKE_NOW:
        return f"Chế độ thử: giả lập thời điểm {FAKE_NOW}"
    if _LIVE["at"] is None:
        return "Chưa tải dữ liệu mới trong lần chạy này"
    t = pd.Timestamp(_LIVE["at"]).strftime("%H:%M:%S")
    return (f"DNSE · lần tải gần nhất {t}: {_LIVE['msg']}" if _LIVE["ok"]
            else f"Lần tải {t}: {_LIVE['msg']}. Đang dùng dữ liệu đã lưu.")


# ----------------------------------------------------------------------------- định dạng
def num(x, nd: int = 0) -> str:
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "–"
    s = f"{x:,.{nd}f}"
    return s.replace(",", "§").replace(".", ",").replace("§", ".")


def vnd(x) -> str:
    return f"{num(x)} đ"


def money(x, nd: int = 1) -> str:
    """Tiền theo NGHÌN đồng, kiểu Việt Nam (mục 9 của bản yêu cầu): -759,5 nghìn đ.

    Dùng cho câu chuyện, bảng so sánh và kết luận. Số lẻ từng lệnh (phí 2.000 đ) vẫn dùng `vnd`.
    """
    try:
        f = float(x)
    except (TypeError, ValueError):
        return "–"
    if not np.isfinite(f):
        return "–"
    return num(f / 1000, nd) + " nghìn đ"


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


# Biểu đồ nến 5 phút: bỏ hẳn khoảng trống của thứ Bảy, Chủ nhật (không giao dịch),
# nghỉ trưa 11:30–13:00 và ngoài giờ 15:00–09:00 — nếu không, đồ thị có mảng trắng rất lớn.
RANGEBREAKS = [
    dict(bounds=["sat", "mon"]),
    dict(bounds=[11.5, 13], pattern="hour"),
    dict(bounds=[15, 9], pattern="hour"),
]


def plotly_theme(fig):
    """Áp font, nền và đường lưới theo bảng màu chung cho mọi biểu đồ Plotly."""
    fig.update_layout(font=dict(family="Inter, -apple-system, 'Segoe UI', Roboto, sans-serif", size=12,
                                color=SLATE),
                      paper_bgcolor=SURFACE, plot_bgcolor=SURFACE,
                      colorway=[TEAL, SLATE, "#D97706", "#7C3AED", MUTED],
                      hoverlabel=dict(bgcolor=SURFACE, bordercolor=LINE, font=dict(color=SLATE)))
    fig.update_xaxes(gridcolor=LINE, linecolor=LINE, zerolinecolor=LINE, tickfont=dict(color=MUTED))
    fig.update_yaxes(gridcolor=LINE, linecolor=LINE, zerolinecolor=LINE, tickfont=dict(color=MUTED))
    return fig


def pill(text: str, color: str) -> str:
    return (f"<span class='vf-pill' style='background:{color}22; color:{color}; "
            f"border:1px solid {color}55'>{esc(text)}</span>")


def term(t: str) -> str:
    """Thuật ngữ có tooltip (title) khi rê chuột."""
    tip = GLOSSARY.get(t, "")
    return f"<abbr title='{esc(tip)}' style='text-decoration: underline dotted'>{esc(t)}</abbr>" if tip else esc(t)


# ----------------------------------------------------------------------------- khối giao diện dùng chung
CHIP_STYLES = {                     # (màu chữ, màu nền, màu chấm — chấm None thì không vẽ)
    "info": (SLATE, "#F1F5F9", None),
    "live": (TEAL, PALE, UP),
    "idle": ("#475569", "#F1F5F9", "#94A3B8"),
    "warn": ("#B45309", "#FEF3C7", "#D97706"),
}


def chip(text: str, kind: str = "info") -> str:
    """Chip trạng thái: luôn có chữ, màu chỉ là phụ (kèm chấm màu khi cần)."""
    fg, bg, dot = CHIP_STYLES.get(kind, CHIP_STYLES["info"])
    mark = f"<span class='vf-dot' style='background:{dot}'></span>" if dot else ""
    return (f"<span class='vf-chip' style='background:{bg};color:{fg};border-color:{fg}33'>"
            f"{mark}{esc(text)}</span>")


def page_header(title: str, subtitle: str = "", chips=None) -> None:
    """Đầu trang dùng chung cho cả 11 trang: tiêu đề, một dòng phụ đề, hàng chip trạng thái.

    `chips` nhận danh sách chuỗi hoặc (chữ, loại) với loại ∈ info/live/idle/warn.
    `subtitle` là chuỗi HTML do chính mã nguồn soạn (không nhận dữ liệu người dùng).
    """
    out = [f"<div class='vf-head'><h1>{esc(title)}</h1>"]
    if subtitle:
        out.append(f"<p class='vf-sub'>{subtitle}</p>")
    if chips:
        out.append("<div class='vf-chips'>"
                   + "".join(chip(*c) if isinstance(c, (tuple, list)) else chip(c) for c in chips)
                   + "</div>")
    out.append("</div>")
    st.markdown("".join(out), unsafe_allow_html=True)


def kpi(label: str, value: str, delta: str = "", delta_kind: str = "", note: str = "") -> str:
    """Một thẻ KPI (trả HTML, ghép hàng bằng `kpi_row`).

    `delta` khi có chiều tăng/giảm được đóng thành chip nền xanh nhạt/đỏ nhạt, luôn kèm mũi tên và dấu
    +/- của chính chuỗi nên người đọc không phụ thuộc vào màu.
    """
    if delta:
        if delta_kind in ("up", "down"):
            mark = "▲" if delta_kind == "up" else "▼"
            delta_html = (f"<div class='k-delta'><span class='k-chip {delta_kind}'>"
                          f"{mark} {esc(delta)}</span></div>")
        else:
            delta_html = f"<div class='k-delta'>{esc(delta)}</div>"
    else:
        delta_html = ""
    note_html = f"<div class='k-note'>{esc(note)}</div>" if note else ""
    return (f"<div class='vf-kpi'><div class='k-label'>{esc(label)}</div>"
            f"<div class='k-value'>{esc(value)}</div>{delta_html}{note_html}</div>")


def kpi_row(cards: list[str]) -> None:
    """Hàng thẻ KPI: tự co giãn thành một cột trên màn hình hẹp."""
    st.markdown("<div class='vf-grid'>" + "".join(cards) + "</div>", unsafe_allow_html=True)


def market_status(d: E.Demo) -> tuple[str, str]:
    """(nhãn, loại chip) của trạng thái phiên — chữ luôn nói rõ, không dựa vào màu."""
    return ("Đang giao dịch · dữ liệu live", "live") if is_live(d) else ("Ngoài giờ · chế độ phát lại", "idle")


def expert() -> bool:
    return bool(st.session_state.get("expert", False))


# ----------------------------------------------------------------------------- khung trang
def setup_page():
    st.markdown(CSS, unsafe_allow_html=True)


def sidebar(d: E.Demo):
    with st.sidebar:
        label, kind = market_status(d)
        dot = UP if kind == "live" else "#94A3B8"
        st.markdown(
            "<div class='vf-brand'>"
            "<div class='vf-brand-name'>VN30Forecast AI</div>"
            "<div class='vf-brand-sub'>Dự báo VN30 nến 5 phút và tín hiệu VN30F1M · "
            "Đề tài NCKH, nhóm WE, I-TECH INNOVATORS</div>"
            f"<div class='vf-status {kind}'><span class='vf-dot' style='background:{dot}'></span>"
            f"{esc(label)}</div>"
            "</div>", unsafe_allow_html=True)
        st.toggle("Chế độ chuyên gia", key="expert",
                  help="Hiện thêm số liệu kỹ thuật: kiểm định thống kê, chi tiết chi phí, bảng đầy đủ.")
        st.divider()
        st.caption(f"Nến mới nhất: {hhmm(d.last_bar)} {dmy(d.last_bar)}")
        st.caption(live_status())
        if st.button("Tải nến mới từ DNSE", use_container_width=True):
            ok, msg = update_data()
            (st.success if ok else st.warning)(msg)
        st.divider()
        st.caption(DISCLAIMER)


def footer():
    st.divider()
    st.caption(DISCLAIMER + " Nguồn dữ liệu: HOSE/HNX qua DNSE. Mã nguồn và kết quả: repo của nhóm.")
