"""ARIMA(p,0,q) có hằng số trên chuỗi log-return trong phiên (bỏ nến đầu phiên).

Fit trên Train; dự báo một bước, cập nhật trạng thái bằng giá thật qua Validation rồi Test, tham số giữ nguyên.
Lưu ý: chuỗi được nối liền giữa các phiên nên trạng thái ARIMA mang thông tin cuối phiên trước sang phiên sau
(thông tin quá khứ, không phải rò rỉ, nhưng khác quy tắc cửa sổ của mô hình học sâu).
"""
from __future__ import annotations

import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from vn30.m2_2_du_lieu.data import SplitData
from vn30.m2_4_du_bao.metrics import compute_metrics
from vn30.utils import log


def _fit(y_train, order):
    from statsmodels.tsa.arima.model import ARIMA
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return ARIMA(np.asarray(y_train, float), order=tuple(order), trend="c").fit()


def _onestep(res, y_new):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return np.asarray(res.extend(np.asarray(y_new, float)).fittedvalues, float)


def select_order(data: SplitData, orders, out_dir: Path):
    """Chọn bậc theo MAE trên Validation (điểm VN30)."""
    ytr, yva = data.y[data.idx["train"]], data.y[data.idx["val"]]
    rows = []
    for order in orders:
        t0 = time.time()
        try:
            res = _fit(ytr, order)
            pv = _onestep(res, yva)
            m = compute_metrics(data.actual_close("val"), data.prev_close("val") * np.exp(pv), data.prev_close("val"))
            rows.append({"order": str(tuple(order)), "val_MAE": m["MAE"], "val_RMSE": m["RMSE"], "val_DA": m["DA"],
                         "AIC": float(res.aic), "seconds": round(time.time() - t0, 1)})
            log(f"  ARIMA{tuple(order)}: Val MAE={m['MAE']:.4f}, RMSE={m['RMSE']:.4f}")
        except Exception as e:  # noqa: BLE001
            log(f"  ARIMA{tuple(order)} lỗi: {e}")
    if not rows:
        raise RuntimeError("Không cấu hình ARIMA nào chạy được.")
    tab = pd.DataFrame(rows).sort_values(["val_MAE", "val_RMSE"]).reset_index(drop=True)
    tab.to_csv(out_dir / "chon_tham_so_arima.csv", index=False, encoding="utf-8-sig")
    return [int(x) for x in tab.loc[0, "order"].strip("()").split(",")]


def predict(data: SplitData, order, splits=("val", "test")):
    res = _fit(data.y[data.idx["train"]], order)
    fv = _onestep(res, np.concatenate([data.y[data.idx[s]] for s in ("val", "test")]))
    n_val = len(data.idx["val"])
    parts = {"val": fv[:n_val], "test": fv[n_val:]}
    return {s: parts[s] for s in splits}
