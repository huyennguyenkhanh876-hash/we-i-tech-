"""Tin tức thị trường cho trang Tổng quan (nguồn công khai, không cần API key).

Nguồn: RSS công khai của CafeF. Tiêu đề được lọc theo hai nhóm giống cách nhóm tách tin ở môđun cảm xúc
(`src/vn30/m2_3_tinh_cam/sentiment.py`): tin vĩ mô/thị trường chung và tin doanh nghiệp thuộc rổ VN30 —
cộng thêm nhóm phái sinh VN30F1M. Chỉ để đọc tham khảo: mô hình KHÔNG dùng tin tức (paper kết luận tin
không cải thiện dự báo), nên phần này không được dùng để sinh tín hiệu.

Không có mạng hoặc nguồn đổi định dạng: trả về danh sách rỗng, giao diện tự ẩn khối tin.
"""
from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import datetime

FEEDS = (
    "https://cafef.vn/thi-truong-chung-khoan.rss",
    "https://cafef.vn/doanh-nghiep.rss",
)
SOURCE = "CafeF"
TIMEOUT = 8

# Rổ VN30 dùng để nhận diện tiêu đề liên quan (chỉ để lọc hiển thị, không dùng cho mô hình).
VN30_TICKERS = ("ACB", "BCM", "BID", "BVH", "CTG", "FPT", "GAS", "GVR", "HDB", "HPG", "MBB", "MSN", "MWG",
                "PLX", "POW", "SAB", "SHB", "SSB", "SSI", "STB", "TCB", "TPB", "VCB", "VHM", "VIB", "VIC",
                "VJC", "VNM", "VPB", "VRE")
MACRO_WORDS = ("VN-Index", "VNIndex", "VN30", "chứng khoán", "thị trường", "khối ngoại", "nhà đầu tư",
               "thanh khoản", "ngân hàng", "lãi suất", "tỷ giá", "chỉ số")
DERIV_WORDS = ("phái sinh", "VN30F1M", "hợp đồng tương lai", "đáo hạn")


@dataclass
class Headline:
    title: str
    link: str
    published: datetime | None
    group: str          # "Phái sinh" | "Doanh nghiệp VN30" | "Thị trường"


def _text(node, tag: str) -> str:
    el = node.find(tag)
    return (el.text or "").strip() if el is not None and el.text else ""


def _parse_date(raw: str) -> datetime | None:
    if not raw:
        return None
    for fmt in ("%a, %d %b %Y %H:%M:%S %z", "%a, %d %b %Y %H:%M:%S %Z",
                "%a, %d %b %y %H:%M:%S %z", "%a, %d %b %y %H:%M:%S %Z"):   # CafeF dùng năm 2 chữ số
        try:
            return datetime.strptime(raw.strip(), fmt)
        except ValueError:
            continue
    try:                                     # một số feed trả ISO
        return datetime.fromisoformat(raw.strip())
    except ValueError:
        return None


def classify(title: str) -> str | None:
    """Nhóm tin của một tiêu đề; None nếu không liên quan tới VN30/thị trường."""
    low = title.lower()
    if any(w.lower() in low for w in DERIV_WORDS):
        return "Phái sinh"
    if any(re.search(rf"\b{t}\b", title) for t in VN30_TICKERS):
        return "Doanh nghiệp VN30"
    if any(w.lower() in low for w in MACRO_WORDS):
        return "Thị trường"
    return None


def _fetch(url: str) -> list[Headline]:
    import urllib.request

    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (VN30Forecast demo)"})
    with urllib.request.urlopen(req, timeout=TIMEOUT) as resp:      # noqa: S310 - URL hằng, không do người dùng nhập
        raw = resp.read()
    root = ET.fromstring(raw)                                        # noqa: S314 - feed tin, không phải XML tin cậy
    out = []
    for item in root.iter("item"):
        title = _text(item, "title")
        if not title:
            continue
        out.append(Headline(title=title, link=_text(item, "link"), published=_parse_date(_text(item, "pubDate")),
                            group=classify(title) or ""))
    return [h for h in out if h.group]


def headlines(limit: int = 8) -> list[Headline]:
    """Tin mới nhất đã lọc, mới nhất trước. Lỗi mạng/định dạng → []."""
    seen: dict[str, Headline] = {}
    for url in FEEDS:
        try:
            for h in _fetch(url):
                seen.setdefault(h.title, h)
        except Exception:                                           # noqa: BLE001 - nguồn ngoài, không được làm sập trang
            continue
    items = list(seen.values())
    # Ưu tiên tin phái sinh, rồi tin VN30, rồi thị trường; trong mỗi nhóm mới nhất trước.
    order = {"Phái sinh": 0, "Doanh nghiệp VN30": 1, "Thị trường": 2}
    floor = datetime(1970, 1, 1)
    items.sort(key=lambda h: (order.get(h.group, 9), -(h.published or floor).timestamp()))
    return items[:limit]
