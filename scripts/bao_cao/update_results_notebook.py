#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Chạy lại notebooks/ket_qua.ipynb và lưu kết quả (bảng, biểu đồ) vào chính file đó.

Được gọi tự động ở cuối scripts/run_experiment.py (trừ --quick), hoặc chạy tay:
    .venv\\Scripts\\python.exe scripts\\bao_cao\\update_results_notebook.py
"""
from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
NOTEBOOK = REPO / "notebooks" / "ket_qua.ipynb"


def update(path: Path = NOTEBOOK) -> bool:
    try:
        import nbformat
        from nbclient import NotebookClient
    except ImportError:
        print("Chưa cài nbclient/ipykernel: .venv\\Scripts\\python.exe -m pip install nbclient nbformat ipykernel")
        return False
    if sys.platform == "win32":   # tránh cảnh báo zmq với vòng lặp sự kiện mặc định của Windows
        import asyncio
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    nb = nbformat.read(path, as_version=4)
    for i, cell in enumerate(nb.cells):          # nbformat mới yêu cầu mỗi ô có id
        cell.setdefault("id", f"cell-{i}")
    NotebookClient(nb, timeout=900, kernel_name="python3",
                   resources={"metadata": {"path": str(path.parent)}}).execute()
    nbformat.write(nb, path)
    print(f"Đã cập nhật {path}")
    return True


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    sys.exit(0 if update() else 1)
