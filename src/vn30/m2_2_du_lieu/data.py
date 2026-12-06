"""Đọc dữ liệu giá, chia Train/Validation/Test theo ngày và tạo cửa sổ.

Quy tắc:
- Nến cần dự báo j phải có vị trí trong ngày >= 1 (nến đầu phiên không được dự báo), nên mọi mô hình,
  kể cả Naive và ARIMA, được chấm trên cùng một tập nến.
- Cửa sổ của j là tối đa L nến liền trước trong CÙNG NGÀY (được vượt nghỉ trưa, không vượt qua ngày).
- Chuẩn hóa đặc trưng và biến mục tiêu chỉ dùng thống kê của Train.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

REQUIRED = ["Date", "Open", "High", "Low", "Close", "Volume"]


def load_prices(path) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"Thiếu cột {missing}; các cột hiện có: {list(df.columns)}")
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    for c in REQUIRED[1:]:
        df[c] = pd.to_numeric(df[c].astype(str).str.replace(",", "", regex=False), errors="coerce")
    df = (df.dropna(subset=REQUIRED).sort_values("Date")
            .drop_duplicates(subset=["Date"], keep="last").reset_index(drop=True))
    if (df[["Open", "High", "Low", "Close"]] <= 0).any().any():
        raise ValueError("Có giá <= 0, không tính được log-return.")
    df["day"] = df["Date"].dt.normalize()
    df["pos"] = df.groupby("day").cumcount()   # vị trí nến trong ngày, 0 = nến đầu phiên
    return df


class SplitData:
    """Một cách chia Train/Validation/Test theo ngày của nến cần dự báo."""

    def __init__(self, df: pd.DataFrame, feats_raw: np.ndarray, train_end, val_end, test_end,
                 cross_day: bool = False):
        # cross_day=True: cửa sổ được lấy qua các phiên trước (biến thể lookback dài của bước 5);
        # mặc định False giữ đúng quy tắc của bước 1–5 (không vượt qua ngày).
        self.cross_day = bool(cross_day)
        if len(feats_raw) != len(df):
            raise ValueError("Ma trận đặc trưng không cùng số dòng với dữ liệu giá.")
        self.dates = df["Date"]
        self.close = df["Close"].to_numpy(float)
        self.pos = df["pos"].to_numpy()
        te, ve, ze = pd.Timestamp(train_end), pd.Timestamp(val_end), pd.Timestamp(test_end)
        targets = np.where(self.pos >= 1)[0]
        td = self.dates.iloc[targets]
        self.idx = {
            "train": targets[(td < te).to_numpy()],
            "val": targets[((td >= te) & (td < ve)).to_numpy()],
            "test": targets[((td >= ve) & (td < ze)).to_numpy()],
        }
        self.bounds = (str(te.date()), str(ve.date()), str(ze.date()))
        train_rows = (self.dates < te).to_numpy()
        mu = feats_raw[train_rows].mean(0)
        sd = feats_raw[train_rows].std(0)
        sd[sd < 1e-12] = 1.0
        self.feat_mu, self.feat_sd = mu, sd                          # lưu lại để xuất gói mô hình (bước 5)
        self.feats =((feats_raw - mu) / sd).astype(np.float32)   # scaler chỉ fit trên Train
        self.y = np.full(len(self.close), np.nan)
        self.y[1:] = np.log(self.close[1:] / self.close[:-1])     # chỉ dùng tại nến pos >= 1
        ytr = self.y[self.idx["train"]]
        self.y_mean, self.y_std = float(ytr.mean()), float(ytr.std())
        self._cache: dict = {}

    @property
    def n_features(self) -> int:
        return self.feats.shape[1]

    def windows(self, split: str, L: int):
        """Trả về (X, lengths, y_scaled). X đặt dữ liệu thật ở đầu, phần đệm (0) ở cuối."""
        key = (split, L)
        if key not in self._cache:
            idx = self.idx[split]
            avail = idx if self.cross_day else self.pos[idx]   # số nến liền trước được phép dùng
            lengths = np.minimum(avail, L).astype(np.int64)
            X = np.zeros((len(idx), L, self.n_features), dtype=np.float32)
            for k, (j, ln) in enumerate(zip(idx, lengths)):
                X[k, :ln] = self.feats[j - ln:j]
            ys = ((self.y[idx] - self.y_mean) / self.y_std).astype(np.float32)
            self._cache[key] = (X, lengths, ys)
        return self._cache[key]

    def lags(self, split: str, L: int):
        """Cửa sổ trải phẳng cho mô hình cây (bước 1b/3b): cột k*F..(k+1)*F−1 là nến thứ k+1 TRƯỚC nến cần dự báo
        (k = 0 là nến liền trước). Cùng quy tắc cửa sổ với windows(): không vượt qua ngày (trừ khi cross_day);
        phần thiếu lịch sử để NaN (LightGBM và Random Forest xử lý được NaN). Trả về (X 2 chiều, y_scaled)."""
        key = ("lags", split, L)
        if key not in self._cache:
            idx = self.idx[split]
            avail = idx if self.cross_day else self.pos[idx]
            X = np.full((len(idx), L, self.n_features), np.nan, dtype=np.float32)
            for k in range(L):
                ok = avail >= k + 1
                X[ok, k] = self.feats[idx[ok] - (k + 1)]
            ys = ((self.y[idx] - self.y_mean) / self.y_std).astype(np.float32)
            self._cache[key] = (X.reshape(len(idx), L * self.n_features), ys)
        return self._cache[key]

    def prev_close(self, split):
        return self.close[self.idx[split] - 1]

    def actual_close(self, split):
        return self.close[self.idx[split]]

    def target_dates(self, split):
        return self.dates.iloc[self.idx[split]].to_numpy()

    def describe(self) -> str:
        parts = []
        for s in ["train", "val", "test"]:
            d = self.dates.iloc[self.idx[s]]
            if len(d):
                parts.append(f"{s}: {len(d):,} nến dự báo, {d.dt.normalize().nunique()} phiên, "
                             f"{d.min():%d/%m/%Y}-{d.max():%d/%m/%Y}")
            else:
                parts.append(f"{s}: 0 nến")
        return " | ".join(parts)
