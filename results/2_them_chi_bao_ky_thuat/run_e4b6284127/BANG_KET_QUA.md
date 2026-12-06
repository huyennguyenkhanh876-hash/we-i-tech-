# Bảng kết quả – Bước 2 – + Chỉ báo kỹ thuật

Bước 2 – + Chỉ báo kỹ thuật — đặc trưng: ohlcv, context, technical. Tập Test: 2026-01-01 đến trước 2026-05-30, 4,422 nến (không gồm nến đầu phiên), mọi mô hình chấm trên cùng tập nến. Học sâu: trung bình ± độ lệch chuẩn qua 5 seed (trung bình chỉ số, không phải trung bình dự báo). DA bỏ các nến giá không đổi. Δ = (MAE_mốc − MAE_mô hình) / MAE_mốc × 100%, dương là MAE giảm.

| Mô hình | Số seed | MAE | RMSE | MAPE (%) | DA (%) | Δ MAE so với Naive (%) | Ghi chú |
|---|---|---|---|---|---|---|---|
| Naive (giữ nguyên giá) | — (tất định) | 2.2881 | 3.2777 | 0.1160 | — | — | Mốc tham chiếu |
| BiLSTM (Bước 1 – So sánh mô hình (giá OHLCV)) | 5 | 2.2648 ± 0.0032 | 3.2617 ± 0.0092 | 0.1148 ± 0.0002 | 56.71 ± 0.32 | +1.02 | Thí nghiệm liền trước (mốc ablation) |
| BiLSTM (Bước 2 – + Chỉ báo kỹ thuật) | 5 | 2.2710 ± 0.0105 | 3.2707 ± 0.0184 | 0.1152 ± 0.0005 | 55.76 ± 0.38 | +0.75 | Bước đang xét; L24_h64_d0.2_lr0.001; Δ MAE so với bước trước: -0.27% |

## Kết luận

QUY TẮC ABLATION (chốt trước khi chạy Test): nhóm đặc trưng mới của [Bước 2 – + Chỉ báo kỹ thuật] có đóng góp khi BiLSTM [Bước 2 – + Chỉ báo kỹ thuật] đạt CẢ BA điều kiện so với BiLSTM [Bước 1 – So sánh mô hình (giá OHLCV)] (cùng tham số, cùng seed, cùng tập nến):
  (1) MAE trung bình trên Test thấp hơn;
  (2) Diebold-Mariano (sai số tuyệt đối, Newey-West) có p < 0.05 và mô hình mới có sai số nhỏ hơn;
  (3) MAE thấp hơn ở đa số (> một nửa) cửa sổ walk-forward.

BiLSTM (Bước 2 – + Chỉ báo kỹ thuật) so với BiLSTM (Bước 1 – So sánh mô hình (giá OHLCV)): (1) MAE 2.2710 vs 2.2648 -> KHÔNG; (2) DM p = 0.2707 -> KHÔNG; (3) thắng 0/4 cửa sổ walk-forward -> KHÔNG.

KẾT LUẬN: Không khác biệt có ý nghĩa giữa [Bước 2 – + Chỉ báo kỹ thuật] và [Bước 1 – So sánh mô hình (giá OHLCV)].
So với Naive: MAE BiLSTM 2.2710 vs Naive 2.2881, DM p = 0.2068 -> BiLSTM chưa tốt hơn Naive một cách có ý nghĩa.