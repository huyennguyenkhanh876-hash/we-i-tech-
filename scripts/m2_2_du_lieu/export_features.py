#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Xuất ma trận đặc trưng của từng thí nghiệm ra data/processed/ để xem, mô tả trong paper, hoặc kiểm tra.

Với mỗi thí nghiệm eX, tạo 3 file:
    features_eX.csv             mỗi dòng một nến: Date, split (train/val/test/ngoai), is_target, các cột đặc trưng
    features_eX_mo_ta.csv       thống kê mô tả từng đặc trưng trên Train + tương quan với lợi suất nến kế tiếp
    features_eX_tuong_quan.csv  ma trận tương quan giữa các đặc trưng trên Train

Giá trị là đặc trưng GỐC, trước khi chuẩn hóa. Khi train, mô hình dùng bản đã chuẩn hóa bằng trung bình và độ lệch
chuẩn của Train. Script chỉ đọc dữ liệu và code tính đặc trưng, không train, không đụng tới kết quả trong results/.

Ví dụ:
    .venv\\Scripts\\python.exe scripts\\m2_2_du_lieu\\export_features.py --config configs\\2_them_chi_bao_ky_thuat.yaml
    .venv\\Scripts\\python.exe scripts\\m2_2_du_lieu\\export_features.py --all
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from vn30.config import load_config  # noqa: E402
from vn30.m2_2_du_lieu.data import load_prices  # noqa: E402
from vn30.m2_2_du_lieu.features import build_features, feature_versions  # noqa: E402


def export_one(config_path: Path, data_dir: Path, out_dir: Path) -> None:
    cfg = load_config(config_path)
    exp = cfg["experiment"]
    df = load_prices(data_dir / cfg["data"]["prices"])
    try:
        X, names = build_features(df, cfg["features"], cfg, data_dir)
    except (NotImplementedError, FileNotFoundError) as e:
        print(f"[{exp}] bỏ qua: {e}")
        return

    sp = cfg["split"]
    te, ve, ze = (pd.Timestamp(sp[k]) for k in ("train_end", "val_end", "test_end"))
    d = df["Date"]
    split = np.select([d < te, d < ve, d < ze], ["train", "val", "test"], default="ngoai")

    feats = pd.DataFrame(X, columns=names)
    out = pd.concat([df[["Date"]].reset_index(drop=True),
                     pd.DataFrame({"split": split, "is_target": (df["pos"] >= 1).to_numpy()}), feats], axis=1)
    out_dir.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_dir / f"features_{exp}.csv", index=False, encoding="utf-8-sig")

    # Thống kê trên Train; tương quan với lợi suất nến t+1 trong cùng phiên
    c = df["Close"].to_numpy(float)
    nxt = np.r_[np.log(c[1:] / c[:-1]), np.nan]
    same_day = np.r_[df["day"].to_numpy()[1:] == df["day"].to_numpy()[:-1], False]
    tr = split == "train"
    ok = tr & same_day
    ftr = feats[tr]
    desc = ftr.describe(percentiles=[0.01, 0.5, 0.99]).T
    corr_next = {n: (np.corrcoef(feats.loc[ok, n], nxt[ok])[0, 1] if feats.loc[ok, n].std() > 0 else np.nan)
                 for n in names}
    desc["tuong_quan_voi_loi_suat_nen_sau"] = pd.Series(corr_next)
    desc["t_stat"] = desc["tuong_quan_voi_loi_suat_nen_sau"] * np.sqrt(ok.sum())
    desc.index.name = "dac_trung"
    desc.to_csv(out_dir / f"features_{exp}_mo_ta.csv", encoding="utf-8-sig")
    ftr.corr().to_csv(out_dir / f"features_{exp}_tuong_quan.csv", encoding="utf-8-sig")

    print(f"[{exp}] {len(names)} đặc trưng, {len(out):,} dòng ({tr.sum():,} dòng Train) -> "
          f"{out_dir / f'features_{exp}.csv'}")
    print(f"       phiên bản: {feature_versions(cfg['features'])}")


def main():
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    ap = argparse.ArgumentParser(description="Xuất ma trận đặc trưng của từng thí nghiệm ra data/processed/.")
    ap.add_argument("--config", nargs="+", help="một hoặc nhiều file cấu hình, ví dụ configs/2_them_chi_bao_ky_thuat.yaml")
    ap.add_argument("--all", action="store_true", help="xuất cho mọi configs/e*.yaml")
    ap.add_argument("--data-dir", default=str(REPO / "data"))
    ap.add_argument("--out-dir", default=str(REPO / "data" / "processed"))
    a = ap.parse_args()
    paths = sorted((REPO / "configs").glob("e*.yaml")) if a.all else [Path(p) for p in (a.config or [])]
    if not paths:
        ap.error("cần --config hoặc --all")
    for p in paths:
        export_one(p, Path(a.data_dir), Path(a.out_dir))


if __name__ == "__main__":
    main()
