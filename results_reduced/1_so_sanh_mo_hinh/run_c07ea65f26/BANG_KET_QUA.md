# Bảng kết quả – Bước 1 – So sánh mô hình (giá OHLCV)

Bước 1 – So sánh mô hình (giá OHLCV) — đặc trưng: ohlcv, context. Tập Test: 2026-01-01 đến trước 2026-05-30, 4,422 nến (không gồm nến đầu phiên), mọi mô hình chấm trên cùng tập nến. Học sâu: trung bình ± độ lệch chuẩn qua 3 seed (trung bình chỉ số, không phải trung bình dự báo). DA bỏ các nến giá không đổi. Δ = (MAE_mốc − MAE_mô hình) / MAE_mốc × 100%, dương là MAE giảm.

| Mô hình | Số seed | MAE | RMSE | MAPE (%) | DA (%) | Δ MAE so với Naive (%) | Ghi chú |
|---|---|---|---|---|---|---|---|
| Naive (giữ nguyên giá) | — (tất định) | 2.2881 | 3.2777 | 0.1160 | — | — | Mốc tham chiếu |
| ARIMA(2, 0, 1) | — (tất định) | 2.2900 | 3.2901 | 0.1161 | 52.27 | -0.08 | Baseline thống kê |
| RNN | 3 | 2.2630 ± 0.0019 | 3.2642 ± 0.0009 | 0.1148 ± 0.0001 | 55.71 ± 0.53 | +1.10 | Baseline học sâu; L24_h64_d0.2_lr0.001 |
| LSTM | 3 | 2.2591 ± 0.0078 | 3.2491 ± 0.0100 | 0.1145 ± 0.0004 | 56.36 ± 0.25 | +1.27 | Baseline học sâu; L24_h64_d0.2_lr0.001 |
| LSTM tương đương tham số BiLSTM | 3 | 2.2584 ± 0.0025 | 3.2554 ± 0.0084 | 0.1145 ± 0.0001 | 56.78 ± 0.82 | +1.30 | Kiểm soát số tham số; L24_h64_d0.2_lr0.001 |
| BiLSTM (Bước 1 – So sánh mô hình (giá OHLCV)) | 3 | 2.2646 ± 0.0048 | 3.2638 ± 0.0123 | 0.1148 ± 0.0003 | 56.56 ± 0.27 | +1.03 | Mô hình chính; L24_h64_d0.2_lr0.001 |

## Kết luận

QUY TẮC (chốt trước khi chạy Test): BiLSTM mạnh hơn LSTM khi đạt CẢ BA điều kiện, so với cả LSTM và LSTM tương đương tham số:
  (1) MAE trung bình trên Test thấp hơn;
  (2) Diebold-Mariano (sai số tuyệt đối, Newey-West) có p < 0.05 và mô hình mới có sai số nhỏ hơn;
  (3) MAE thấp hơn ở đa số (> một nửa) cửa sổ walk-forward.

BiLSTM so với LSTM: (1) MAE 2.2646 vs 2.2591 -> KHÔNG; (2) DM p = 0.1057 -> KHÔNG; (3) thắng 2/4 cửa sổ walk-forward -> KHÔNG.
BiLSTM so với LSTM tương đương tham số BiLSTM: (1) MAE 2.2646 vs 2.2584 -> KHÔNG; (2) DM p = 0.1027 -> KHÔNG; (3) thắng 1/4 cửa sổ walk-forward -> KHÔNG.

KẾT LUẬN: Không khác biệt có ý nghĩa giữa BiLSTM và LSTM.
So với Naive: MAE BiLSTM 2.2646 vs Naive 2.2881, DM p = 0.0866 -> BiLSTM chưa tốt hơn Naive một cách có ý nghĩa.