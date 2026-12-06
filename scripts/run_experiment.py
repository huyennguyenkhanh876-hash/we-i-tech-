#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Chạy MỘT bước nghiên cứu theo file cấu hình (muốn chạy cả chuỗi ablation: scripts/run_ablation.py).

Ví dụ (PowerShell, đứng ở thư mục gốc của repo):
    .venv\\Scripts\\python.exe scripts\\run_experiment.py --config configs\\1_so_sanh_mo_hinh.yaml --quick   # chạy thử
    .venv\\Scripts\\python.exe scripts\\run_experiment.py --config configs\\1_so_sanh_mo_hinh.yaml           # chạy thật

Chạy thật xong: bảng kết quả được chép vào reports/ket_qua/<tên bước>/, gói mô hình (bước 5) vào models/.
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from vn30.config import apply_quick, load_config  # noqa: E402
from vn30.m2_4_du_bao.pipeline import run_experiment  # noqa: E402

REPORT_FILES = ("BANG_KET_QUA.md", "BANG_KET_QUA.docx", "KET_LUAN.txt")


def _utf8_console() -> None:
    """Tránh lỗi in tiếng Việt khi đầu ra bị chuyển hướng ra file trên Windows."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass


def _keep_awake(on: bool) -> None:
    """Windows: giữ máy không tự ngủ trong lúc chạy (không ngăn được việc gập máy hay tắt máy)."""
    if sys.platform != "win32":
        return
    try:
        import ctypes
        ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
        flags = ES_CONTINUOUS | (ES_SYSTEM_REQUIRED if on else 0)
        ctypes.windll.kernel32.SetThreadExecutionState(flags)
    except Exception:  # noqa: BLE001
        pass


def publish(cfg: dict, run_dir: Path) -> None:
    """Chép bảng kết quả của lần chạy thật vào reports/ và gói mô hình vào models/ (phần được đưa lên git)."""
    out = REPO / "reports" / "ket_qua" / cfg["experiment"]
    out.mkdir(parents=True, exist_ok=True)
    for f in REPORT_FILES:
        if (run_dir / f).exists():
            shutil.copy2(run_dir / f, out / f)
    if cfg.get("xuat_mo_hinh") and (run_dir / "bundle").exists():
        dst = REPO / cfg["xuat_mo_hinh"]
        shutil.rmtree(dst, ignore_errors=True)
        shutil.copytree(run_dir / "bundle", dst)
    print(f"Đã chép bảng kết quả vào {out}" + (f" và gói mô hình vào {cfg['xuat_mo_hinh']}"
                                                if cfg.get("xuat_mo_hinh") else ""))


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Chạy một bước nghiên cứu theo file cấu hình YAML.")
    ap.add_argument("--config", required=True, help="ví dụ configs/1_so_sanh_mo_hinh.yaml")
    ap.add_argument("--data-dir", default=str(REPO / "data"), help="thư mục chứa raw/ và processed/")
    ap.add_argument("--budget", default="full", choices=["full", "reduced"],
                    help="full (mặc định, chính thức) | reduced: lưới nhỏ hơn, ghi vào results_reduced/")
    ap.add_argument("--results-dir", default=None, help="mặc định: results/ (full) hoặc results_reduced/ (reduced)")
    ap.add_argument("--quick", action="store_true", help="chạy thử: lưới nhỏ, ít epoch, Test giả trong 2025")
    ap.add_argument("--force-rerun-test", action="store_true",
                    help="bỏ khóa Test; chỉ dùng khi bắt buộc và phải ghi rõ trong báo cáo")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--allow-sleep", action="store_true", help="cho phép Windows tự ngủ trong lúc chạy")
    ap.add_argument("--no-notebook", action="store_true",
                    help="không tự chạy lại notebooks/ket_qua.ipynb sau khi chạy xong")
    return ap


def resolve_results_dir(a) -> None:
    """Mỗi mức budget một thư mục kết quả riêng, để không lẫn kết quả reduced với kết quả chính thức."""
    if a.results_dir is None:
        a.results_dir = str(REPO / ("results" if a.budget == "full" else f"results_{a.budget}"))
    elif a.budget != "full" and Path(a.results_dir).resolve() == (REPO / "results").resolve():
        raise SystemExit("Không ghi kết quả reduced vào results/ (thư mục của kết quả chính thức).")


def run_one(config: str, a) -> Path:
    resolve_results_dir(a)
    cfg = load_config(config, a.budget)
    if a.quick:
        cfg = apply_quick(cfg)
    cfg.pop("quick", None)
    _keep_awake(not a.allow_sleep)
    try:
        if cfg.get("pipeline") == "trading":           # bước 5: mô hình cho sản phẩm + chiến lược giao dịch
            from vn30.m2_5_giao_dich.trading_pipeline import run_trading
            run_dir = run_trading(cfg, Path(a.data_dir), Path(a.results_dir), REPO, a.force_rerun_test, a.device)
        else:
            run_dir = run_experiment(cfg, Path(a.data_dir), Path(a.results_dir), REPO, a.force_rerun_test, a.device)
    finally:
        _keep_awake(False)
    if not a.quick and Path(a.results_dir).resolve() == (REPO / "results").resolve():
        publish(cfg, Path(run_dir))
    return Path(run_dir)


def update_notebook() -> None:
    try:
        sys.path.insert(0, str(REPO / "scripts" / "bao_cao"))
        from update_results_notebook import update
        update()
    except Exception as e:  # noqa: BLE001  (không để lỗi notebook làm hỏng lần chạy)
        print(f"Không cập nhật được notebooks/ket_qua.ipynb: {e}")


def main():
    _utf8_console()
    a = build_parser().parse_args()
    run_one(a.config, a)
    if not a.quick and not a.no_notebook and Path(a.results_dir).resolve() == (REPO / "results").resolve():
        update_notebook()


if __name__ == "__main__":
    main()
