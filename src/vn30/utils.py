"""Tiện ích chung: nhật ký, seed, dấu vân tay, ghi CSV từng dòng để chạy tiếp được."""
from __future__ import annotations

import hashlib
import json
import random
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

_LOG_FILE: Path | None = None


def set_log_file(path: Path | None) -> None:
    global _LOG_FILE
    _LOG_FILE = path


def log(msg: str = "") -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    if _LOG_FILE is not None:
        with open(_LOG_FILE, "a", encoding="utf-8") as f:
            f.write(line + "\n")


def md5(obj) -> str:
    return hashlib.md5(json.dumps(obj, sort_keys=True, default=str).encode("utf-8")).hexdigest()[:10]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def append_row(path: Path, row: dict) -> None:
    """Ghi thêm một dòng; nếu file đã có thì xếp cột đúng theo header cũ."""
    if path.exists():
        with open(path, encoding="utf-8") as f:
            header = f.readline().strip().split(",")
        extra = set(row) - set(header)
        if extra:
            raise RuntimeError(f"{path.name}: cột mới {extra} không có trong header; hãy xóa file và chạy lại.")
        pd.DataFrame([row]).reindex(columns=header).to_csv(path, mode="a", header=False, index=False,
                                                           encoding="utf-8")
    else:
        pd.DataFrame([row]).to_csv(path, index=False, encoding="utf-8")


def read_log(path: Path, fingerprint: str) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_csv(path)
    return df[df["fingerprint"] == fingerprint].copy()


def hp_key(hp: dict) -> str:
    if {"lookback", "hidden", "dropout", "lr"} <= set(hp):          # mô hình học sâu (giữ nguyên định dạng cũ)
        return f"L{hp['lookback']}_h{hp['hidden']}_d{hp['dropout']}_lr{hp['lr']}"
    return "_".join(f"{k}{v}" for k, v in hp.items())               # mô hình cây (bước 1b/3b)


def git_commit(repo: Path) -> str:
    """Mã commit hiện tại (thêm '+dirty' nếu có thay đổi chưa commit); 'no-git' nếu không có git."""
    try:
        sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=repo, capture_output=True,
                             text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=repo, capture_output=True,
                               text=True, check=True).stdout.strip()
        return sha + ("+dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "no-git"
