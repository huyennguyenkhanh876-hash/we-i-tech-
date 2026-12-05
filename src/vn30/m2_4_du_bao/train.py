"""Khung train chung cho mọi mô hình học sâu (cùng loss, optimizer, early stopping, clip gradient)."""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn

from vn30.m2_2_du_lieu.data import SplitData
from vn30.m2_4_du_bao.models import build_model, count_params
from vn30.utils import hp_key, set_seed


@torch.no_grad()
def predict_scaled(model, X_t, l_t, bs: int = 2048):
    model.eval()
    return torch.cat([model(X_t[s:s + bs], l_t[s:s + bs]) for s in range(0, len(X_t), bs)])


def train_model(name: str, hp: dict, data: SplitData, seed: int, tcfg: dict, device):
    """Train trên Train, dừng sớm theo Validation loss, trả về mô hình ở epoch tốt nhất."""
    L = hp["lookback"]
    Xtr, ltr, ytr = data.windows("train", L)
    Xva, lva, yva = data.windows("val", L)
    if len(ytr) == 0 or len(yva) == 0:
        raise RuntimeError("Train hoặc Validation rỗng.")
    set_seed(seed)
    model = build_model(name, hp, data.n_features).to(device)
    Xtr_t, ytr_t, ltr_t = torch.from_numpy(Xtr).to(device), torch.from_numpy(ytr).to(device), torch.from_numpy(ltr)
    Xva_t, yva_t, lva_t = torch.from_numpy(Xva).to(device), torch.from_numpy(yva).to(device), torch.from_numpy(lva)
    opt = torch.optim.Adam(model.parameters(), lr=hp["lr"], weight_decay=tcfg["weight_decay"])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=tcfg["lr_patience"])
    loss_fn = nn.HuberLoss(delta=tcfg["huber_delta"])
    gen = torch.Generator().manual_seed(seed)
    bs = tcfg["batch_size"]

    n = len(ytr)
    best_loss, best_state, best_epoch, bad, epoch = math.inf, None, 0, 0, 0
    for epoch in range(1, tcfg["max_epochs"] + 1):
        model.train()
        perm = torch.randperm(n, generator=gen)
        for s in range(0, n, bs):
            b = perm[s:s + bs]
            bd = b.to(device)
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(Xtr_t[bd], ltr_t[b]), ytr_t[bd])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), tcfg["clip_norm"])
            opt.step()
        val_loss = float(loss_fn(predict_scaled(model, Xva_t, lva_t), yva_t).item())
        sched.step(val_loss)
        if val_loss < best_loss - 1e-9:
            best_loss, best_epoch, bad = val_loss, epoch, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}  # bản sao thật
        else:
            bad += 1
            if bad >= tcfg["patience"]:
                break
    if best_state is None:
        raise RuntimeError(f"{name} {hp_key(hp)} seed={seed}: Validation loss không hợp lệ (NaN).")
    model.load_state_dict(best_state)
    return model, {"best_epoch": best_epoch, "epochs_run": epoch, "best_val_loss": best_loss,
                   "n_params": count_params(model), "hidden_used": model.hidden}


def predict_price(model, data: SplitData, split: str, L: int, device):
    """Dự báo log-return rồi đổi về điểm VN30: Close dự báo = Close(j−1) × exp(log-return dự báo)."""
    X, lengths, _ = data.windows(split, L)
    pred = predict_scaled(model, torch.from_numpy(X).to(device), torch.from_numpy(lengths)).cpu().numpy()
    logret = pred.astype(float) * data.y_std + data.y_mean
    return logret, data.prev_close(split) * np.exp(logret)
