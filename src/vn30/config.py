"""Đọc file cấu hình YAML: mỗi bước kế thừa base.yaml qua khóa `base`.

Mỗi cấu hình có:
- `experiment`: tên bước, cũng là tên thư mục kết quả (ví dụ 3_them_phai_sinh);
- `id`: mã cố định (e1, e2, …) dùng cho dấu vân tay thiết kế, để đổi tên bước không làm "đổi thiết kế";
- `label`: tên hiển thị trong bảng kết quả và kết luận.
"""
from __future__ import annotations

import copy
from pathlib import Path

import yaml

# Giao thức so sánh chung: hai bước được đem ra so sánh (compare_with) hoặc dùng chung tham số (hyperparams_from)
# phải giống nhau ở mọi khóa này, nếu không pipeline dừng. Chỉ được khác: features, models, label.
PROTOCOL_KEYS = ["split", "train", "seeds", "walk_forward", "stats"]


def deep_merge(base: dict, override: dict) -> dict:
    """Gộp override vào base; dict được gộp đệ quy, list và giá trị khác bị thay thế."""
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _read(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


BUDGETS = ("full", "reduced")   # full = configs/base.yaml (chính thức); reduced = configs/budget/reduced.yaml


def load_config(path: str | Path, budget: str = "full") -> dict:
    """Đọc cấu hình một bước. budget="reduced": ghi đè configs/budget/reduced.yaml lên base.yaml TRƯỚC khi áp
    phần riêng của bước, nên khóa bước tự đặt (ví dụ seed cuối của bước 5) vẫn giữ nguyên."""
    if budget not in BUDGETS:
        raise ValueError(f"budget phải là một trong {BUDGETS}")
    path = Path(path)
    cfg = _read(path)
    base = cfg.pop("base", None)
    if base:
        cfg = deep_merge(load_config(path.parent / base, budget), cfg)
    elif budget != "full":
        cfg = deep_merge(cfg, _read(path.parent / "budget" / f"{budget}.yaml"))
    return cfg


def experiment_registry(config_dir: str | Path) -> dict:
    """{tên bước: {"id", "label", "file"}} từ mọi file cấu hình trong thư mục."""
    reg = {}
    for p in sorted(Path(config_dir).glob("*.yaml")):
        c = _read(p)
        if c.get("experiment"):
            reg[c["experiment"]] = {"id": c.get("id", c["experiment"]), "label": c.get("label", c["experiment"]),
                                    "file": p.name}
    return reg


def label_of(config_dir, name: str | None) -> str | None:
    if name is None:
        return None
    return experiment_registry(config_dir).get(name, {}).get("label", name)


def apply_quick(cfg: dict) -> dict:
    """Áp phần `quick` của cấu hình (chạy thử, Test giả trong 2025)."""
    quick = cfg.get("quick") or {}
    out = deep_merge(cfg, quick)
    out["is_quick"] = True
    return out


def design_view(cfg: dict, registry: dict | None = None) -> dict:
    """Những phần cấu hình quyết định kết quả (dùng để tạo dấu vân tay của thiết kế).

    Tên bước được thay bằng mã cố định `id`, nên đổi tên file/thư mục không đổi dấu vân tay.
    compare_with chỉ ảnh hưởng phần báo cáo, không ảnh hưởng dự báo, nên không nằm trong dấu vân tay.
    """
    registry = registry or {}
    keys = ["experiment", "data", "split", "features", "models", "hyperparams_from", "grid", "train",
            "arima_orders", "seeds", "walk_forward", "stats", "is_quick"]
    out = {k: cfg.get(k) for k in keys}
    out["experiment"] = cfg.get("id", cfg.get("experiment"))
    # Lưới/khung train của mô hình cây chỉ nằm trong dấu vân tay của bước có mô hình cây (bước 1b/3b),
    # nên dấu vân tay của các bước 1–5 không đổi.
    if set(cfg.get("models") or []) & {"LightGBM", "RandomForest"}:
        out["grid_tree"], out["train_tree"] = cfg.get("grid_tree"), cfg.get("train_tree")
    if out["hyperparams_from"]:
        out["hyperparams_from"] = registry.get(out["hyperparams_from"], {}).get("id", out["hyperparams_from"])
    return out


def protocol_diff(cfg_a: dict, cfg_b: dict) -> list[str]:
    """Các khóa giao thức khác nhau giữa hai cấu hình (rỗng = so sánh được)."""
    diff = [k for k in PROTOCOL_KEYS if cfg_a.get(k) != cfg_b.get(k)]
    if (cfg_a.get("data") or {}).get("prices") != (cfg_b.get("data") or {}).get("prices"):
        diff.append("data.prices")
    return diff
