"""Đăng ký các khoảng dự báo của web (5 phút, 15 phút, …).

Nghiên cứu hiện chỉ có một khoảng: 5 phút. Nhóm đang huấn luyện thêm khoảng 15 phút; khi có gói mô hình,
chỉ cần thêm một mục vào `models/horizons.json` — KHÔNG phải sửa code giao diện.

Định dạng `models/horizons.json`:

    {
      "5":  {"label": "5 phút",  "steps": 1,
             "bundle": "models/m2_5_bilstm_vn30_5m",     "run": "results/5_giao_dich_f1m/run_a819f54161"},
      "15": {"label": "15 phút", "steps": 3,
             "bundle": "models/m2_5_bilstm_vn30_15m",    "run": "results/5b_giao_dich_f1m_15m/run_xxxxxxxx"}
    }

`steps` là số nến 5 phút của khoảng dự báo. Mục nào thiếu thư mục bundle hoặc run thì bị coi là chưa có,
nên web hiện đúng "chưa huấn luyện" thay vì báo lỗi.
"""
from __future__ import annotations

import json
from pathlib import Path

from vn30.m2_6_web_demo import engine as E

REGISTRY = E.ROOT / "models" / "horizons.json"


def registry() -> dict[int, dict]:
    """Toàn bộ mục đã khai báo (kể cả mục chưa có gói mô hình)."""
    try:
        raw = json.loads(REGISTRY.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return {5: {"label": "5 phút", "steps": 1, "bundle": str(E.BUNDLE.relative_to(E.ROOT)),
                    "run": str(E.RUN.relative_to(E.ROOT))}}
    out = {}
    for key, cfg in raw.items():
        try:
            out[int(key)] = dict(cfg)
        except (TypeError, ValueError):
            continue
    return dict(sorted(out.items()))


def _ready(cfg: dict) -> bool:
    bundle, run = cfg.get("bundle"), cfg.get("run")
    return bool(bundle and run) and (E.ROOT / bundle).is_dir() and (E.ROOT / run).is_dir()


def available() -> dict[int, dict]:
    """Các khoảng dự báo dùng được ngay (có gói mô hình + kết quả)."""
    return {m: cfg for m, cfg in registry().items() if _ready(cfg)}


def all_options() -> dict[int, dict]:
    """Mọi khoảng để hiện trong ô chọn, kèm cờ `ready` để giao diện nói rõ mục nào chưa có."""
    reg = registry()
    return {m: {**cfg, "ready": _ready(cfg)} for m, cfg in reg.items()}


def template_entry(minutes: int = 15, steps: int = 3) -> dict:
    """Mục mẫu để dán vào models/horizons.json khi có mô hình mới."""
    tag = f"vn30_{minutes}m"
    return {"label": f"{minutes} phút", "steps": steps,
            "bundle": f"models/m2_5_bilstm_{tag}", "run": f"results/5b_giao_dich_f1m_{tag}/run_xxxxxxxx"}
