"""Phân tích bổ sung cho bước 2, CHỈ chấm trên Validation (không đụng Test):
liệu bước 2 tệ hơn bước 1 có phải do 12 chỉ báo trùng lặp không?

Biến thể (tham số BiLSTM của bước 1, seed như lần chạy cuối, train trên Train, dừng sớm trên Validation như mọi lần chạy):
  bước 1                : 7 đặc trưng
  bước 2 – đủ 12 chỉ báo : bước 1 + 12 chỉ báo (như bước 2 chính thức)
  bước 2 – PCA 3         : bước 1 + 3 thành phần chính của 12 chỉ báo (PCA fit trên Train)
  bước 2 – 4 đại diện   : bước 1 + sma10_rel, span_b_rel, rsi14, macd_hist_rel (mỗi cụm tương quan một đại diện)
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

repo = Path(sys.argv[1])
sys.path.insert(0, str(repo / "src"))
from vn30.config import load_config  # noqa: E402
from vn30.m2_2_du_lieu.data import SplitData, load_prices  # noqa: E402
from vn30.m2_2_du_lieu.features import build_features  # noqa: E402
from vn30.m2_4_du_bao.metrics import compute_metrics  # noqa: E402
from vn30.m2_4_du_bao.train import predict_price, train_model  # noqa: E402

out = open(sys.argv[2], "w", encoding="utf-8")
p = lambda *a: (print(*a, file=out), out.flush())  # noqa: E731
cfg = load_config(repo / "configs" / "2_them_chi_bao_ky_thuat.yaml")
hp = json.loads((repo / "results/1_so_sanh_mo_hinh/TEST_LOCK.json").read_text(encoding="utf-8"))["best_hp"]["BiLSTM"]
df = load_prices(repo / "data" / cfg["data"]["prices"])
X, names = build_features(df, cfg["features"], cfg, repo / "data")
sp = cfg["split"]
train_rows = (df["Date"] < pd.Timestamp(sp["train_end"])).to_numpy()
base_idx = [i for i, n in enumerate(names) if not n.startswith("technical.")]
tech_idx = [i for i, n in enumerate(names) if n.startswith("technical.")]
T = X[:, tech_idx]
mu, sd = T[train_rows].mean(0), T[train_rows].std(0)
Z = (T - mu) / sd
evals, evecs = np.linalg.eigh(np.cov(Z[train_rows].T))
pcs = Z @ evecs[:, ::-1][:, :3]
sub = [names.index(f"technical.{c}") for c in ("sma10_rel", "span_b_rel", "rsi14", "macd_hist_rel")]
variants = {"bước 1": X[:, base_idx], "bước 2 – đủ 12 chỉ báo": X, "bước 2 – PCA 3": np.column_stack([X[:, base_idx], pcs]),
            "bước 2 – 4 đại diện": np.column_stack([X[:, base_idx], X[:, sub]])}
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.backends.cudnn.deterministic = True
p(f"Tham số BiLSTM (của bước 1): {hp} | thiết bị: {device}")
rows = []
for name, feats in variants.items():
    data = SplitData(df, feats, sp["train_end"], sp["val_end"], sp["test_end"])
    maes = []
    for seed in cfg["seeds"]["final"]:
        t0 = time.time()
        model, info = train_model("BiLSTM", hp, data, seed, cfg["train"], device)
        _, pv = predict_price(model, data, "val", hp["lookback"], device)
        maes.append(compute_metrics(data.actual_close("val"), pv, data.prev_close("val"))["MAE"])
        p(f"  {name} seed {seed}: Val MAE {maes[-1]:.4f} ({time.time() - t0:.0f}s, {feats.shape[1]} đặc trưng)")
    rows.append({"bien_the": name, "so_dac_trung": feats.shape[1], "val_MAE_TB": np.mean(maes),
                 "val_MAE_sd": np.std(maes, ddof=1), "tung_seed": [round(m, 4) for m in maes]})
R = pd.DataFrame(rows)
mae_buoc1 = R.loc[R["bien_the"] == "bước 1", "val_MAE_TB"].iloc[0]
R["delta_so_voi_buoc1_%"] = (mae_buoc1 - R["val_MAE_TB"]) / mae_buoc1 * 100
p("\n" + R.round(4).to_string(index=False))
out.close()
