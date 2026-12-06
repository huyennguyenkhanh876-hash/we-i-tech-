# Bảng kết quả – Bước 3 – + Phái sinh VN30F1M

Bước 3 – + Phái sinh VN30F1M — đặc trưng: ohlcv, context, technical, futures. Tập Test: 2026-01-01 đến trước 2026-05-30, 4,422 nến (không gồm nến đầu phiên), mọi mô hình chấm trên cùng tập nến. Học sâu: trung bình ± độ lệch chuẩn qua 5 seed (trung bình chỉ số, không phải trung bình dự báo). DA bỏ các nến giá không đổi. Δ = (MAE_mốc − MAE_mô hình) / MAE_mốc × 100%, dương là MAE giảm.

| Mô hình | Số seed | MAE | RMSE | MAPE (%) | DA (%) | Δ MAE so với Naive (%) | Ghi chú |
|---|---|---|---|---|---|---|---|
| Naive (giữ nguyên giá) | — (tất định) | 2.2881 | 3.2777 | 0.1160 | — | — | Mốc tham chiếu |
| BiLSTM (Bước 2 – + Chỉ báo kỹ thuật) | 5 | 2.2710 ± 0.0105 | 3.2707 ± 0.0184 | 0.1152 ± 0.0005 | 55.76 ± 0.38 | +0.75 | Thí nghiệm liền trước (mốc ablation) |
| BiLSTM (Bước 3 – + Phái sinh VN30F1M) | 5 | 2.1935 ± 0.0054 | 3.1260 ± 0.0050 | 0.1112 ± 0.0003 | 60.86 ± 0.34 | +4.14 | Bước đang xét; L24_h64_d0.2_lr0.001; Δ MAE so với bước trước: +3.41% |

## Kết luận

QUY TẮC ABLATION (chốt trước khi chạy Test): nhóm đặc trưng mới của [Bước 3 – + Phái sinh VN30F1M] có đóng góp khi BiLSTM [Bước 3 – + Phái sinh VN30F1M] đạt CẢ BA điều kiện so với BiLSTM [Bước 2 – + Chỉ báo kỹ thuật] (cùng tham số, cùng seed, cùng tập nến):
  (1) MAE trung bình trên Test thấp hơn;
  (2) Diebold-Mariano (sai số tuyệt đối, Newey-West) có p < 0.05 và mô hình mới có sai số nhỏ hơn;
  (3) MAE thấp hơn ở đa số (> một nửa) cửa sổ walk-forward.

BiLSTM (Bước 3 – + Phái sinh VN30F1M) so với BiLSTM (Bước 2 – + Chỉ báo kỹ thuật): (1) MAE 2.1935 vs 2.2710 -> ĐẠT; (2) DM p = 0.0000 -> ĐẠT; (3) thắng 4/4 cửa sổ walk-forward -> ĐẠT.

KẾT LUẬN: Nhóm đặc trưng mới của [Bước 3 – + Phái sinh VN30F1M] có đóng góp (đạt cả ba điều kiện).
So với Naive: MAE BiLSTM 2.1935 vs Naive 2.2881, DM p = 0.0000 -> BiLSTM tốt hơn Naive có ý nghĩa.