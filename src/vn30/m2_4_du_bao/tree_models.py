"""Baseline học máy (bước 1b/3b): LightGBM và Random Forest hồi quy, dự báo CÙNG biến mục tiêu với mạng hồi quy.

- Mục tiêu: log-return của nến cần dự báo, chuẩn hóa bằng trung bình/độ lệch chuẩn của Train (như BiLSTM).
- Đầu vào: cửa sổ L nến liền trước trải phẳng (SplitData.lags), cùng quy tắc cửa sổ, cùng scaler fit trên Train.
- LightGBM: loss Huber (cùng delta với mạng nơ-ron), dừng sớm theo loss trên Validation.
- Random Forest: số cây cố định (không có dừng sớm), tiêu chí bình phương sai số.
- Tham số chọn trên Validation theo MAE (điểm VN30), y như mạng nơ-ron (pipeline.tune_trees).
"""
from __future__ import annotations

import itertools
import warnings

import numpy as np

from vn30.m2_2_du_lieu.data import SplitData
from vn30.m2_4_du_bao.models import TREE_MODELS


def tree_grid(cfg: dict, name: str) -> list[dict]:
    """Lưới tham số của một mô hình cây: lookback chung × tham số riêng (configs/base.yaml, khóa grid_tree)."""
    g = cfg["grid_tree"]
    own = g[name]
    keys = list(own)
    return [dict(lookback=L, **dict(zip(keys, vals)))
            for L in g["lookback"] for vals in itertools.product(*(own[k] for k in keys))]


def train_tree(name: str, hp: dict, data: SplitData, seed: int, tcfg: dict, huber_delta: float):
    """Train trên Train (LightGBM dừng sớm theo Validation); trả về (mô hình, thông tin train)."""
    if name not in TREE_MODELS:
        raise ValueError(name)
    L = hp["lookback"]
    Xtr, ytr = data.lags("train", L)
    Xva, yva = data.lags("val", L)
    if len(ytr) == 0 or len(yva) == 0:
        raise RuntimeError("Train hoặc Validation rỗng.")
    if name == "LightGBM":
        import lightgbm as lgb
        model = lgb.LGBMRegressor(
            objective="huber", alpha=huber_delta, n_estimators=tcfg["lgbm_max_trees"], learning_rate=hp["lr"],
            num_leaves=hp["num_leaves"], min_child_samples=tcfg["lgbm_min_leaf"], subsample=tcfg["subsample"],
            subsample_freq=1, colsample_bytree=tcfg["colsample"], reg_lambda=1.0, random_state=seed,
            n_jobs=tcfg.get("n_jobs", -1), deterministic=True, force_row_wise=True, verbose=-1)
        with warnings.catch_warnings():     # LightGBM >= 4.7 báo eval_set sắp đổi tên; giữ để chạy được bản cũ
            warnings.simplefilter("ignore", category=FutureWarning)
            warnings.filterwarnings("ignore", message=".*eval_set.*")
            model.fit(Xtr, ytr, eval_set=[(Xva, yva)], eval_metric="huber",
                      callbacks=[lgb.early_stopping(tcfg["lgbm_patience"], verbose=False)])
        best = int(model.best_iteration_ or tcfg["lgbm_max_trees"])
        val_loss = float(model.best_score_["valid_0"]["huber"])
        n_leaves = int(sum(t["num_leaves"] for t in model.booster_.dump_model(num_iteration=best)["tree_info"]))
        return model, {"best_epoch": best, "epochs_run": int(model.booster_.current_iteration()),
                       "best_val_loss": val_loss, "n_params": n_leaves, "hidden_used": np.nan}
    from sklearn.ensemble import RandomForestRegressor
    model = RandomForestRegressor(
        n_estimators=tcfg["rf_trees"], max_features=hp["max_features"], min_samples_leaf=hp["min_leaf"],
        max_samples=tcfg["rf_max_samples"], n_jobs=tcfg.get("n_jobs", -1), random_state=seed)
    model.fit(Xtr, ytr)
    r = model.predict(Xva) - yva
    a = np.abs(r)
    val_loss = float(np.mean(np.where(a <= huber_delta, 0.5 * r ** 2, huber_delta * (a - 0.5 * huber_delta))))
    return model, {"best_epoch": tcfg["rf_trees"], "epochs_run": tcfg["rf_trees"], "best_val_loss": val_loss,
                   "n_params": int(sum(e.tree_.n_leaves for e in model.estimators_)), "hidden_used": np.nan}


def predict_tree(model, data: SplitData, split: str, L: int):
    """Dự báo log-return rồi đổi về điểm VN30, đúng như predict_price của mạng nơ-ron."""
    X, _ = data.lags(split, L)
    logret = model.predict(X).astype(float) * data.y_std + data.y_mean
    return logret, data.prev_close(split) * np.exp(logret)
