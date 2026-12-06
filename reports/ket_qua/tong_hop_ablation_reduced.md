# Tổng hợp ablation study – mức reduced computational budget

Mọi bước dùng chung giao thức (configs/base.yaml): cùng tập nến Test 01/01–29/05/2026, cùng Validation, cùng khung train, cùng seed, cùng 4 cửa sổ walk-forward. Bước 2–4 dùng đúng tham số BiLSTM đã khóa ở bước 1 và chỉ thêm MỘT nhóm đặc trưng so với bước liền trước. Kết luận theo quy tắc chốt trước: MAE thấp hơn + Diebold–Mariano p < 0,05 + thắng đa số cửa sổ walk-forward.

## 1. So sánh lần lượt từng mô hình (bước 1, cùng đặc trưng giá OHLCV, cùng lưới tham số)

| Mô hình | MAE | DA (%) | Δ MAE so với Naive (%) | DM p so với Naive |
|---|---|---|---|---|
| Naive (giữ nguyên giá) | 2.2881 | — | — | — |
| ARIMA | 2.2900 | 52.27 | -0.08 | 0.7334 |
| RNN | 2.2630 ± 0.0019 | 55.71 | +1.10 | 0.0072 |
| LSTM | 2.2591 ± 0.0078 | 56.36 | +1.27 | 0.0228 |
| LSTM tương đương tham số BiLSTM | 2.2584 ± 0.0025 | 56.78 | +1.30 | 0.0209 |
| BiLSTM | 2.2646 ± 0.0048 | 56.56 | +1.03 | 0.0866 |

## 2. Thêm lần lượt từng nhóm đặc trưng (BiLSTM)

| Bước | Đặc trưng | MAE BiLSTM | DA (%) | Δ MAE so với bước trước (%) | DM p so với bước trước | Thắng walk-forward | Kết luận |
|---|---|---|---|---|---|---|---|
| Bước 1 – So sánh mô hình (giá OHLCV) | ohlcv + context (7 cột) | 2.2646 ± 0.0048 | 56.56 | — | — | — | Không khác biệt có ý nghĩa giữa BiLSTM và LSTM. |
| Bước 2 – + Chỉ báo kỹ thuật | ohlcv + context + technical (19 cột) | 2.2779 ± 0.0080 | 55.82 | -0.59 | 0.0298 | 0/4 | Thêm nhóm đặc trưng mới làm sai số TĂNG có ý nghĩa so với [Bước 1 – So sánh mô hình (giá OHLCV)]. |
| Bước 3 – + Phái sinh VN30F1M | ohlcv + context + technical + futures (25 cột) | 2.1958 ± 0.0039 | 60.78 | +3.60 | 0.0000 | 4/4 | Nhóm đặc trưng mới của [Bước 3 – + Phái sinh VN30F1M] có đóng góp (đạt cả ba điều kiện). |
| Bước 4 – + Tin tức (sentiment) | ohlcv + context + technical + futures + sentiment (31 cột) | 2.1863 ± 0.0087 | 61.30 | +0.43 | 0.0645 | 2/4 | Không khác biệt có ý nghĩa giữa [Bước 4 – + Tin tức (sentiment)] và [Bước 3 – + Phái sinh VN30F1M]. |
