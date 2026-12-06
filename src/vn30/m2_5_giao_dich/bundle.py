"""Bước 5: gói mô hình để dùng lại (Web Demo) mà không cần train lại.

Thư mục bundle/ gồm:
- bundle.json: danh sách đặc trưng ĐÚNG THỨ TỰ, trung bình/độ lệch chuẩn chuẩn hóa (fit trên Train), y_mean/y_std,
  tham số mô hình, hệ số calibration Spot→F1M, ngưỡng z và cấu hình chi phí của chiến lược;
- seed<k>.pt: trọng số BiLSTM của từng seed; dự báo = trung bình các seed (giống lúc chấm Test).

Cách dùng:
    from vn30.m2_5_giao_dich.bundle import load_bundle, predict_logret, signal_from_logret
    b = load_bundle("models/m2_5_bilstm_vn30_5m")
    r_hat = predict_logret(b, feats_raw_window)       # feats_raw_window: (L', n_features) đặc trưng CHƯA chuẩn hóa
                                                      # của tối đa L nến gần nhất TRONG NGÀY, theo b["features"]
                                                      # (nếu b.get("cross_day_window") là True: L nến gần nhất,
                                                      #  được lấy qua các phiên trước)
    sig = signal_from_logret(b, r_hat, ref_price)     # +1 BUY / −1 SELL / 0 HOLD
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from vn30.m2_4_du_bao.models import RecurrentRegressor
from vn30.m2_5_giao_dich.strategy import make_signals


def export_bundle(out_dir: Path, models: dict, data, feature_names, hp, calib, z, tc, extra: dict):
    out_dir.mkdir(parents=True, exist_ok=True)
    for seed, m in models.items():
        torch.save(m.state_dict(), out_dir / f"seed{seed}.pt")
    meta = {"features": list(feature_names), "feat_mu": data.feat_mu.tolist(), "feat_sd": data.feat_sd.tolist(),
            "y_mean": data.y_mean, "y_std": data.y_std, "hp": hp, "seeds": sorted(models),
            "arch": {"cell": "lstm", "bidirectional": True, "num_layers": 1, "head": "linear"},
            "calibration": calib, "z": z, "trading": tc, **extra}
    (out_dir / "bundle.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2, default=float),
                                         encoding="utf-8")
    return out_dir


def load_bundle(path, device="cpu") -> dict:
    path = Path(path)
    meta = json.loads((path / "bundle.json").read_text(encoding="utf-8"))
    nets = []
    for s in meta["seeds"]:
        net = RecurrentRegressor("lstm", len(meta["features"]), meta["hp"]["hidden"], 0.0, True)
        net.load_state_dict(torch.load(path / f"seed{s}.pt", map_location=device))
        net.eval()
        nets.append(net)
    meta["nets"] = nets
    return meta


@torch.no_grad()
def predict_logret(b: dict, window_raw: np.ndarray) -> float:
    L = b["hp"]["lookback"]
    w = np.asarray(window_raw, float)[-L:]
    x = ((w - np.asarray(b["feat_mu"])) / np.asarray(b["feat_sd"])).astype(np.float32)
    xt = torch.from_numpy(x)[None]
    ln = torch.tensor([len(w)])
    preds = [float(net(xt, ln)[0]) for net in b["nets"]]
    return float(np.mean(preds) * b["y_std"] + b["y_mean"])


def signal_from_logret(b: dict, r_hat: float, ref_price: float) -> int:
    c = b["calibration"]
    f_bps = (c["a"] + c["b"] * r_hat) * 1e4
    return int(make_signals(np.array([f_bps]), np.array([ref_price]), b["z"], c["resid_std_bps"], b["trading"])[0])
