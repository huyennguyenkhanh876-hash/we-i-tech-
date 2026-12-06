# Bảng kết quả – Bước 1 – So sánh mô hình (giá OHLCV)

Bước 1 – So sánh mô hình (giá OHLCV) — đặc trưng: ohlcv, context. Tập Test: 2026-01-01 đến trước 2026-05-30, 4,422 nến (không gồm nến đầu phiên), mọi mô hình chấm trên cùng tập nến. Học sâu: trung bình ± độ lệch chuẩn qua 5 seed (trung bình chỉ số, không phải trung bình dự báo). DA bỏ các nến giá không đổi. Δ = (MAE_mốc − MAE_mô hình) / MAE_mốc × 100%, dương là MAE giảm.

| Mô hình | Số seed | MAE | RMSE | MAPE (%) | DA (%) | Δ MAE so với Naive (%) | Ghi chú |
|---|---|---|---|---|---|---|---|
| Naive (giữ nguyên giá) | — (tất định) | 2.2881 | 3.2777 | 0.1160 | — | — | Mốc tham chiếu |
| ARIMA(2, 0, 1) | — (tất định) | 2.2900 | 3.2901 | 0.1161 | 52.27 | -0.08 | Baseline thống kê |
| RNN | 5 | 2.2589 ± 0.0062 | 3.2588 ± 0.0058 | 0.1146 ± 0.0003 | 55.63 ± 0.33 | +1.28 | Baseline học sâu; L12_h64_d0.1_lr0.0005 |
| LSTM | 5 | 2.2624 ± 0.0092 | 3.2553 ± 0.0115 | 0.1147 ± 0.0005 | 56.87 ± 0.22 | +1.12 | Baseline học sâu; L24_h64_d0.1_lr0.0005 |
| LSTM tương đương tham số BiLSTM | 5 | 2.2620 ± 0.0057 | 3.2612 ± 0.0125 | 0.1147 ± 0.0003 | 56.55 ± 0.36 | +1.14 | Kiểm soát số tham số; L36_h64_d0.1_lr0.001 |
| BiLSTM (Bước 1 – So sánh mô hình (giá OHLCV)) | 5 | 2.2648 ± 0.0032 | 3.2617 ± 0.0092 | 0.1148 ± 0.0002 | 56.71 ± 0.32 | +1.02 | Mô hình chính; L24_h64_d0.2_lr0.001 |

## Kết luận

QUY TẮC (chốt trước khi chạy Test): BiLSTM mạnh hơn LSTM khi đạt CẢ BA điều kiện, so với cả LSTM và LSTM tương đương tham số:
  (1) MAE trung bình trên Test thấp hơn;
  (2) Diebold-Mariano (sai số tuyệt đối, Newey-West) có p < 0.05 và mô hình mới có sai số nhỏ hơn;
  (3) MAE thấp hơn ở đa số (> một nửa) cửa sổ walk-forward.

BiLSTM so với LSTM: (1) MAE 2.2648 vs 2.2624 -> KHÔNG; (2) DM p = 0.4192 -> KHÔNG; (3) thắng 3/4 cửa sổ walk-forward -> ĐẠT.
BiLSTM so với LSTM tương đương tham số BiLSTM: (1) MAE 2.2648 vs 2.2620 -> KHÔNG; (2) DM p = 0.3615 -> KHÔNG; (3) thắng 2/4 cửa sổ walk-forward -> KHÔNG.

KẾT LUẬN: Không khác biệt có ý nghĩa giữa BiLSTM và LSTM.
So với Naive: MAE BiLSTM 2.2648 vs Naive 2.2881, DM p = 0.0907 -> BiLSTM chưa tốt hơn Naive một cách có ý nghĩa.