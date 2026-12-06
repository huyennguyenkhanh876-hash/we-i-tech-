# Bảng kết quả – Bước 4 – + Tin tức (sentiment)

Bước 4 – + Tin tức (sentiment) — đặc trưng: ohlcv, context, technical, futures, sentiment. Tập Test: 2026-01-01 đến trước 2026-05-30, 4,422 nến (không gồm nến đầu phiên), mọi mô hình chấm trên cùng tập nến. Học sâu: trung bình ± độ lệch chuẩn qua 5 seed (trung bình chỉ số, không phải trung bình dự báo). DA bỏ các nến giá không đổi. Δ = (MAE_mốc − MAE_mô hình) / MAE_mốc × 100%, dương là MAE giảm.

| Mô hình | Số seed | MAE | RMSE | MAPE (%) | DA (%) | Δ MAE so với Naive (%) | Ghi chú |
|---|---|---|---|---|---|---|---|
| Naive (giữ nguyên giá) | — (tất định) | 2.2881 | 3.2777 | 0.1160 | — | — | Mốc tham chiếu |
| BiLSTM (Bước 3 – + Phái sinh VN30F1M) | 5 | 2.1935 ± 0.0054 | 3.1260 ± 0.0050 | 0.1112 ± 0.0003 | 60.86 ± 0.34 | +4.14 | Thí nghiệm liền trước (mốc ablation) |
| BiLSTM (Bước 4 – + Tin tức (sentiment)) | 5 | 2.1939 ± 0.0122 | 3.1306 ± 0.0158 | 0.1113 ± 0.0006 | 61.03 ± 0.47 | +4.12 | Bước đang xét; L24_h64_d0.2_lr0.001; Δ MAE so với bước trước: -0.02% |

## Kết luận

QUY TẮC ABLATION (chốt trước khi chạy Test): nhóm đặc trưng mới của [Bước 4 – + Tin tức (sentiment)] có đóng góp khi BiLSTM [Bước 4 – + Tin tức (sentiment)] đạt CẢ BA điều kiện so với BiLSTM [Bước 3 – + Phái sinh VN30F1M] (cùng tham số, cùng seed, cùng tập nến):
  (1) MAE trung bình trên Test thấp hơn;
  (2) Diebold-Mariano (sai số tuyệt đối, Newey-West) có p < 0.05 và mô hình mới có sai số nhỏ hơn;
  (3) MAE thấp hơn ở đa số (> một nửa) cửa sổ walk-forward.

BiLSTM (Bước 4 – + Tin tức (sentiment)) so với BiLSTM (Bước 3 – + Phái sinh VN30F1M): (1) MAE 2.1939 vs 2.1935 -> KHÔNG; (2) DM p = 0.9173 -> KHÔNG; (3) thắng 3/4 cửa sổ walk-forward -> ĐẠT.

KẾT LUẬN: Không khác biệt có ý nghĩa giữa [Bước 4 – + Tin tức (sentiment)] và [Bước 3 – + Phái sinh VN30F1M].
So với Naive: MAE BiLSTM 2.1939 vs Naive 2.2881, DM p = 0.0000 -> BiLSTM tốt hơn Naive có ý nghĩa.