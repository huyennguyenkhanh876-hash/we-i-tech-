"""Bước 5: chọn đặc trưng bằng Random Forest, CHỈ dùng Train.

Quy trình (chốt trước, ghi trong configs/5_giao_dich_f1m.yaml):
- Nhóm cố định (luôn giữ): ohlcv + context. Ứng viên: các nhóm còn lại (technical, futures), trừ cột bị loại.
- Mẫu: mỗi nến cần dự báo j trong Train, đầu vào là đặc trưng của nến j−1 (nến cuối của cửa sổ), mục tiêu là
  log-return của nến j. Chỉ dùng nến có pos >= 1, giống tập nến mà mô hình được chấm.
- 3 fold theo thời gian, đều nằm TRONG Train: fold k fit RF trên mọi nến trước mốc bắt đầu của cửa sổ đánh giá k.
- Độ quan trọng = MSE tăng thêm khi hoán vị theo khối (block permutation, khối 12 nến, lặp 5 lần) trên cửa sổ đánh giá.
  Hoán vị theo khối giữ cấu trúc tự tương quan, tránh thổi phồng độ quan trọng của đặc trưng trơn.
- Giữ ứng viên có độ quan trọng > 0 ở ít nhất `min_folds` fold, tối đa `max_per_group` cột mỗi nhóm (xếp theo độ
  quan trọng trung bình).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _block_permute(col: np.ndarray, block: int, rng) -> np.ndarray:
    n = len(col)
    starts = np.arange(0, n, block)
    order = rng.permutation(len(starts))
    return np.concatenate([col[starts[i]:starts[i] + block] for i in order])[:n]


def block_permutation_importance(model, X, y, block: int, repeats: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    base = float(np.mean((model.predict(X) - y) ** 2))
    imp = np.zeros(X.shape[1])
    for c in range(X.shape[1]):
        losses = []
        for _ in range(repeats):
            Xp = X.copy()
            Xp[:, c] = _block_permute(X[:, c], block, rng)
            losses.append(float(np.mean((model.predict(Xp) - y) ** 2)))
        imp[c] = np.mean(losses) - base
    return imp


def select_features(df: pd.DataFrame, feats_raw: np.ndarray, names: list[str], train_end, fs_cfg: dict,
                    log=print):
    """Trả về (danh sách tên đã chọn theo đúng thứ tự trong `names`, bảng độ quan trọng)."""
    from sklearn.ensemble import RandomForestRegressor

    fixed_groups = set(fs_cfg["fixed_groups"])
    cand_idx = [i for i, n in enumerate(names) if n.split(".")[0] not in fixed_groups]
    fixed_idx = [i for i, n in enumerate(names) if n.split(".")[0] in fixed_groups]

    pos = df["pos"].to_numpy()
    dates = df["Date"]
    close = df["Close"].to_numpy(float)
    j = np.where((pos >= 1) & (dates < pd.Timestamp(train_end)).to_numpy())[0]
    X_all = feats_raw[j - 1]
    y_all = np.log(close[j] / close[j - 1])
    d_all = dates.iloc[j].to_numpy()

    rf_kw = dict(fs_cfg["rf"])
    rows = []
    for k, (a, b) in enumerate(fs_cfg["folds"], 1):
        a, b = np.datetime64(pd.Timestamp(a)), np.datetime64(pd.Timestamp(b))
        if b > np.datetime64(pd.Timestamp(train_end)):
            raise ValueError(f"Fold {k} vượt ra ngoài Train ({b} > {train_end}).")
        fit, ev = d_all < a, (d_all >= a) & (d_all < b)
        rf = RandomForestRegressor(n_jobs=-1, **rf_kw)
        rf.fit(X_all[fit], y_all[fit])
        imp = block_permutation_importance(rf, X_all[ev], y_all[ev], fs_cfg["block"], fs_cfg["repeats"],
                                           seed=rf_kw.get("random_state", 0) + k)
        for i, v in enumerate(imp):
            rows.append({"fold": k, "feature": names[i], "importance": float(v),
                         "fit_rows": int(fit.sum()), "eval_rows": int(ev.sum())})
        log(f"  RF fold {k}: fit {int(fit.sum()):,} nến (< {str(a)[:10]}), đánh giá {int(ev.sum()):,} nến "
            f"({str(a)[:10]} -> {str(b)[:10]})")
    imp_df = pd.DataFrame(rows)
    piv = imp_df.pivot(index="feature", columns="fold", values="importance")
    summ = pd.DataFrame({"feature": piv.index, "importance_mean": piv.mean(axis=1).to_numpy(),
                         "folds_positive": (piv > 0).sum(axis=1).to_numpy()})
    summ["group"] = summ["feature"].str.split(".").str[0]
    summ["fixed"] = summ["feature"].isin([names[i] for i in fixed_idx])
    summ["eligible"] = (~summ["fixed"]) & (summ["folds_positive"] >= fs_cfg["min_folds"]) & \
        (summ["importance_mean"] > 0)
    chosen = set()
    for g, grp in summ[summ["eligible"]].groupby("group"):
        chosen |= set(grp.sort_values("importance_mean", ascending=False)["feature"].head(fs_cfg["max_per_group"]))
    summ["selected"] = summ["fixed"] | summ["feature"].isin(chosen)
    summ = summ.sort_values(["selected", "importance_mean"], ascending=[False, False]).reset_index(drop=True)
    selected = [n for n in names if n in set(summ.loc[summ["selected"], "feature"])]
    return selected, summ, imp_df
