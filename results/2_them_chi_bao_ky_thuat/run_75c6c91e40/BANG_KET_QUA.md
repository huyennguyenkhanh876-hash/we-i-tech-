# Bảng kết quả – Bước 2 – + Chỉ báo kỹ thuật

Bước 2 – + Chỉ báo kỹ thuật — đặc trưng: ohlcv, context, technical. Tập Test: 2026-01-01 đến trước 2026-05-30, 4,422 nến (không gồm nến đầu phiên), mọi mô hình chấm trên cùng tập nến. Học sâu: trung bình ± độ lệch chuẩn qua 3 seed (trung bình chỉ số, không phải trung bình dự báo). DA bỏ các nến giá không đổi. Δ = (MAE_mốc − MAE_mô hình) / MAE_mốc × 100%, dương là MAE giảm.

| Mô hình | Số seed | MAE | RMSE | MAPE (%) | DA (%) | Δ MAE so với Naive (%) | Ghi chú |
|---|---|---|---|---|---|---|---|
| Naive (giữ nguyên giá) | — (tất định) | 2.2881 | 3.2777 | 0.1160 | — | — | Mốc tham chiếu |
| BiLSTM (Bước 1 – So sánh mô hình (giá OHLCV)) | 3 | 2.2646 ± 0.0048 | 3.2638 ± 0.0123 | 0.1148 ± 0.0003 | 56.56 ± 0.27 | +1.03 | Thí nghiệm liền trước (mốc ablation) |
| BiLSTM (Bước 2 – + Chỉ báo kỹ thuật) | 3 | 2.2779 ± 0.0080 | 3.2841 ± 0.0167 | 0.1155 ± 0.0004 | 55.82 ± 0.42 | +0.45 | Bước đang xét; L24_h64_d0.2_lr0.001; Δ MAE so với bước trước: -0.59% |

## Kết luận

QUY TẮC ABLATION (chốt trước khi chạy Test): nhóm đặc trưng mới của [Bước 2 – + Chỉ báo kỹ thuật] có đóng góp khi BiLSTM [Bước 2 – + Chỉ báo kỹ thuật] đạt CẢ BA điều kiện so với BiLSTM [Bước 1 – So sánh mô hình (giá OHLCV)] (cùng tham số, cùng seed, cùng tập nến):
  (1) MAE trung bình trên Test thấp hơn;
  (2) Diebold-Mariano (sai số tuyệt đối, Newey-West) có p < 0.05 và mô hình mới có sai số nhỏ hơn;
  (3) MAE thấp hơn ở đa số (> một nửa) cửa sổ walk-forward.

BiLSTM (Bước 2 – + Chỉ báo kỹ thuật) so với BiLSTM (Bước 1 – So sánh mô hình (giá OHLCV)): (1) MAE 2.2779 vs 2.2646 -> KHÔNG; (2) DM p = 0.0298 -> KHÔNG; (3) thắng 0/4 cửa sổ walk-forward -> KHÔNG.

KẾT LUẬN: Thêm nhóm đặc trưng mới làm sai số TĂNG có ý nghĩa so với [Bước 1 – So sánh mô hình (giá OHLCV)].
So với Naive: MAE BiLSTM 2.2779 vs Naive 2.2881, DM p = 0.4686 -> BiLSTM chưa tốt hơn Naive một cách có ý nghĩa.