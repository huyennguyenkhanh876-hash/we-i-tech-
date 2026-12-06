# Tổng hợp ablation study

Mọi bước dùng chung giao thức (configs/base.yaml): cùng tập nến Test 01/01–29/05/2026, cùng Validation, cùng khung train, cùng seed, cùng 4 cửa sổ walk-forward. Bước 2–4 dùng đúng tham số BiLSTM đã khóa ở bước 1 và chỉ thêm MỘT nhóm đặc trưng so với bước liền trước. Kết luận theo quy tắc chốt trước: MAE thấp hơn + Diebold–Mariano p < 0,05 + thắng đa số cửa sổ walk-forward.

## 1. So sánh lần lượt từng mô hình (bước 1, cùng đặc trưng giá OHLCV, cùng lưới tham số)

| Mô hình | MAE | DA (%) | Δ MAE so với Naive (%) | DM p so với Naive |
|---|---|---|---|---|
| Naive (giữ nguyên giá) | 2.2881 | — | — | — |
| ARIMA | 2.2900 | 52.27 | -0.08 | 0.7334 |
| RNN | 2.2589 ± 0.0062 | 55.63 | +1.28 | 0.0056 |
| LSTM | 2.2624 ± 0.0092 | 56.87 | +1.12 | 0.0699 |
| LSTM tương đương tham số BiLSTM | 2.2620 ± 0.0057 | 56.55 | +1.14 | 0.0653 |
| BiLSTM | 2.2648 ± 0.0032 | 56.71 | +1.02 | 0.0907 |

## 2. Thêm lần lượt từng nhóm đặc trưng (BiLSTM)

| Bước | Đặc trưng | MAE BiLSTM | DA (%) | Δ MAE so với bước trước (%) | DM p so với bước trước | Thắng walk-forward | Kết luận |
|---|---|---|---|---|---|---|---|
| Bước 1 – So sánh mô hình (giá OHLCV) | ohlcv + context (7 cột) | 2.2648 ± 0.0032 | 56.71 | — | — | — | Không khác biệt có ý nghĩa giữa BiLSTM và LSTM. |
| Bước 2 – + Chỉ báo kỹ thuật | ohlcv + context + technical (19 cột) | 2.2710 ± 0.0105 | 55.76 | -0.27 | 0.2707 | 0/4 | Không khác biệt có ý nghĩa giữa [Bước 2 – + Chỉ báo kỹ thuật] và [Bước 1 – So sánh mô hình (giá OHLCV)]. |
| Bước 3 – + Phái sinh VN30F1M | ohlcv + context + technical + futures (25 cột) | 2.1935 ± 0.0054 | 60.86 | +3.41 | 0.0000 | 4/4 | Nhóm đặc trưng mới của [Bước 3 – + Phái sinh VN30F1M] có đóng góp (đạt cả ba điều kiện). |
| Bước 4 – + Tin tức (sentiment) | ohlcv + context + technical + futures + sentiment (31 cột) | 2.1939 ± 0.0122 | 61.03 | -0.02 | 0.9173 | 3/4 | Không khác biệt có ý nghĩa giữa [Bước 4 – + Tin tức (sentiment)] và [Bước 3 – + Phái sinh VN30F1M]. |

## 3. Baseline học máy (LightGBM, Random Forest; cùng đặc trưng, cùng tập nến với BiLSTM)

| Bước | Mô hình | MAE | DA (%) | Δ MAE so với Naive (%) | DM p so với Naive | MAE BiLSTM cùng đặc trưng | DM p so với BiLSTM | Thắng BiLSTM walk-forward |
|---|---|---|---|---|---|---|---|---|
| Bước 1b – Baseline học máy (giá OHLCV) | LightGBM | 2.2474 ± 0.0010 | 56.49 | +1.78 | 0.0000 | 2.2648 | 0.0516 | 2/4 |
| Bước 1b – Baseline học máy (giá OHLCV) | Random Forest | 2.2471 ± 0.0020 | 56.56 | +1.79 | 0.0000 | 2.2648 | 0.0498 | 1/4 |
| Bước 3b – Baseline học máy (+ phái sinh VN30F1M) | LightGBM | 2.1766 ± 0.0026 | 61.27 | +4.87 | 0.0000 | 2.1935 | 0.0784 | 2/4 |
| Bước 3b – Baseline học máy (+ phái sinh VN30F1M) | Random Forest | 2.1887 ± 0.0010 | 60.61 | +4.35 | 0.0000 | 2.1935 | 0.7128 | 2/4 |
