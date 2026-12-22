#!/usr/bin/env python
"""Kiểm tra web demo bằng AppTest — KHÔNG cần trình duyệt, chạy trong ~20 giây.

Vì sao có script này: mỗi lệnh điều khiển trình duyệt thật (browse/Playwright) tốn 0,5–3 giây cho một
vòng gọi, cộng thời gian Streamlit khởi tạo session và nạp model mỗi lần `navigate`. Kiểm bằng AppTest
chạy ngay trong tiến trình: trang đầu ~3–5 giây (nạp model), các trang sau 0,1–0,6 giây.

Dùng trình duyệt CHỈ cho việc AppTest không thấy được: bố cục thật, bề rộng 390 px, iframe của sàn
giao dịch, và ảnh chụp cho tài liệu.

    .venv/bin/python scripts/web_check.py              # kiểm 11 trang + vài con số chốt
    .venv/bin/python scripts/web_check.py --only perf module6
    .venv/bin/python scripts/web_check.py --with-pytest
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from streamlit.testing.v1 import AppTest  # noqa: E402

# (module, chữ phải có trên trang, nhãn)
PAGES = [
    ("overview", "Tổng quan thị trường", "Tổng quan"),
    ("trade", "Chọn phiên để giao dịch thử", "Sàn giao dịch thử"),  # nội dung sàn nằm trong st.iframe → AppTest không thấy
    ("charts", "Dữ liệu thị trường", "Dữ liệu thị trường"),
    ("home", "Dự báo VN30", "Dự báo (bài báo)"),
    ("multi_horizon", "Dự báo đa khung", "Đa khung (module 5)"),
    ("signals", "Tín hiệu giao dịch", "Tín hiệu (bài báo)"),
    ("module6", "Tín hiệu và backtest (module 6)", "Module 6"),
    ("performance", "Hiệu năng mô hình", "Hiệu năng"),
    ("strategy", "Hiệu quả chiến lược", "Hiệu quả chiến lược"),
    ("model", "Về mô hình", "Về mô hình"),
    ("upload", "Thử với dữ liệu của bạn", "Thử dữ liệu"),
]

SCRIPT = """
import sys
sys.path.insert(0, 'src')
from vn30.m2_6_web_demo.views import {module} as V
V.render()
"""

BAD = ("Traceback", "AttributeError", "ModuleNotFoundError", "KeyError", "StreamlitPageNotFound",
       "Error running app")


def _text(at: AppTest) -> str:
    parts = [str(m.value) for m in at.markdown] + [str(c.value) for c in at.caption]
    parts += [str(x.value) for x in at.subheader] + [str(x.value) for x in at.title]
    for box in (at.info, at.warning, at.success, at.error):
        parts += [str(x.value) for x in box]
    # nhãn của widget KHÔNG nằm trong markdown/caption — phải lấy riêng
    for attr in ("selectbox", "radio", "multiselect", "slider", "select_slider", "toggle",
                 "date_input", "button", "text_input", "file_uploader", "checkbox"):
        for w in getattr(at, attr, []) or []:
            parts.append(str(getattr(w, "label", "") or ""))
    return "\n".join(parts)


def check_page(module: str, must_have: str) -> tuple[bool, str, float]:
    t0 = time.perf_counter()
    at = AppTest.from_string(SCRIPT.format(module=module), default_timeout=600).run()
    took = time.perf_counter() - t0
    if at.exception:
        return False, f"exception: {str(at.exception[0].value)[:120]}", took
    text = _text(at)
    if must_have not in text:
        return False, f"thiếu chữ '{must_have}'", took
    hit = next((b for b in BAD if b in text), None)
    if hit:
        return False, f"lộ lỗi '{hit}'", took
    return True, "ok", took


def check_numbers() -> list[tuple[str, bool, str]]:
    """Vài con số chốt: nếu sai thì đã có thay đổi dữ liệu/kết quả, phải xem lại."""
    out = []
    from vn30.m2_6_web_demo import analytics as A
    from vn30.m2_6_web_demo import forecast_models as FM
    from vn30.m2_6_web_demo import module6 as M

    row = A.metrics_table()
    mae = row[(row["Mô hình"] == "BiLSTM (đầy đủ đặc trưng)") & row["Đoạn"].astype(str).str.startswith("Test")]["MAE"].iloc[0]
    out.append(("bước 5 · MAE Test = 1,5969", abs(float(mae) - 1.5968995480310915) < 1e-9, f"{mae:.4f}"))

    comp = M.comparison()
    ai = comp[comp["strategy"] == "ai_bilstm"].iloc[0]
    out.append(("m6 · bộ chốt v1.1.0 · Net PnL = +3.374.292,30", abs(float(ai["net_pnl_vnd"]) - 3374292.30) < 0.05,
                f"{ai['net_pnl_vnd']:.2f}"))
    try:
        comp_paper = M.comparison("bai_bao")
    except TypeError:
        out.append(("m6 · bộ quy tắc ban đầu · Net PnL = +2.656.318,55", False,
                    "comparison() chưa nhận tham số rules"))
    else:
        ai_paper = comp_paper[comp_paper["strategy"] == "ai_bilstm"].iloc[0]
        out.append(("m6 · bộ quy tắc ban đầu · Net PnL = +2.656.318,55",
                    abs(float(ai_paper["net_pnl_vnd"]) - 2656318.55) < 0.05,
                    f"{ai_paper['net_pnl_vnd']:.2f}"))

    f = [x for x in FM.all_forecasts() if "error" not in x]
    out.append(("module 5 · đủ 3 khung dự báo (5m/30m/60m)", len(f) == 3, f"{len(f)} khung"))
    out.append(("module 5 · tín hiệu hợp lệ", all(x["signal"] in {"BUY", "SELL", "HOLD"} for x in f),
                ", ".join(x["signal"] for x in f)))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=None, help="chỉ kiểm các module này")
    ap.add_argument("--with-pytest", action="store_true", help="chạy thêm tests/test_web_pages.py")
    args = ap.parse_args()

    todo = [p for p in PAGES if not args.only or p[0] in args.only]
    print(f"Kiểm {len(todo)} trang bằng AppTest\n" + "-" * 62)
    ok_all = True
    total = 0.0
    for module, must, label in todo:
        ok, why, took = check_page(module, must)
        total += took
        ok_all &= ok
        print(f"{'PASS' if ok else 'FAIL'}  {label:26s} {took:5.1f}s  {why}")

    print("-" * 62)
    print(f"Tổng thời gian render: {total:.1f}s\n")
    print("Số liệu chốt")
    for name, ok, detail in check_numbers():
        ok_all &= ok
        print(f"{'PASS' if ok else 'FAIL'}  {name:38s} {detail}")

    if args.with_pytest:
        print("\nChạy tests/test_web_pages.py …")
        import subprocess

        code = subprocess.call([sys.executable, "-m", "pytest", "-q", "tests/test_web_pages.py"], cwd=ROOT)
        ok_all &= code == 0

    print("\nKẾT QUẢ:", "ĐẠT" if ok_all else "CÓ LỖI")
    return 0 if ok_all else 1


if __name__ == "__main__":
    raise SystemExit(main())
