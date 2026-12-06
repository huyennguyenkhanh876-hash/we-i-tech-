#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Cập nhật dữ liệu live cho Web Demo: tải nến 5 phút mới từ DNSE, nối vào data/live/ (không sửa data/processed/).

Chạy sau giờ đóng cửa (sau 14:50) mỗi ngày giao dịch, hoặc bất kỳ lúc nào (nến đang chạy dở bị bỏ qua):

    .venv\\Scripts\\python.exe scripts\\m2_2_du_lieu\\update_live_data.py

Lần đầu: data/live/ được tạo từ data/processed/*_ext.csv rồi nối thêm. Các lần sau: chỉ nối phần mới.
Web Demo đọc bằng vn30.m2_2_du_lieu.live.live_config(cfg_bước_5). Chi tiết: data/live/README.md.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from vn30.m2_2_du_lieu.live import update_live  # noqa: E402


def main():
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    ap = argparse.ArgumentParser(description="Nối nến 5 phút mới của VN30, VN30F1M vào data/live/.")
    ap.add_argument("--data-dir", default=str(REPO / "data"))
    ap.add_argument("--overlap-days", type=int, default=5, help="tải lại bao nhiêu ngày gần nhất để kiểm tra khớp")
    a = ap.parse_args()
    info = update_live(a.data_dir, overlap_days=a.overlap_days)
    for sym, r in info["chuoi"].items():
        print(f"{sym}: trùng khớp {r['nen_trung_khop']} nến, thêm {r['nen_moi_lan_nay']} nến mới; "
              f"nến cuối {r['nen_cuoi']} (sau Test: {r['nen_moi_sau_test']} nến) -> data/{r['file']}")
    print(json.dumps({"cap_nhat_luc": info["cap_nhat_luc"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
