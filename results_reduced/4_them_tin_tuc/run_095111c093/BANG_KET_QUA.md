# Bảng kết quả – Bước 4 – + Tin tức (sentiment)

Bước 4 – + Tin tức (sentiment) — đặc trưng: ohlcv, context, technical, futures, sentiment. Tập Test: 2026-01-01 đến trước 2026-05-30, 4,422 nến (không gồm nến đầu phiên), mọi mô hình chấm trên cùng tập nến. Học sâu: trung bình ± độ lệch chuẩn qua 3 seed (trung bình chỉ số, không phải trung bình dự báo). DA bỏ các nến giá không đổi. Δ = (MAE_mốc − MAE_mô hình) / MAE_mốc × 100%, dương là MAE giảm.

| Mô hình | Số seed | MAE | RMSE | MAPE (%) | DA (%) | Δ MAE so với Naive (%) | Ghi chú |
|---|---|---|---|---|---|---|---|
| Naive (giữ nguyên giá) | — (tất định) | 2.2881 | 3.2777 | 0.1160 | — | — | Mốc tham chiếu |
| BiLSTM (Bước 3 – + Phái sinh VN30F1M) | 3 | 2.1958 ± 0.0039 | 3.1290 ± 0.0041 | 0.1114 ± 0.0002 | 60.78 ± 0.39 | +4.03 | Thí nghiệm liền trước (mốc ablation) |
| BiLSTM (Bước 4 – + Tin tức (sentiment)) | 3 | 2.1863 ± 0.0087 | 3.1207 ± 0.0115 | 0.1109 ± 0.0004 | 61.30 ± 0.29 | +4.45 | Bước đang xét; L24_h64_d0.2_lr0.001; Δ MAE so với bước trước: +0.43% |

## Kết luận

QUY TẮC ABLATION (chốt trước khi chạy Test): nhóm đặc trưng mới của [Bước 4 – + Tin tức (sentiment)] có đóng góp khi BiLSTM [Bước 4 – + Tin tức (sentiment)] đạt CẢ BA điều kiện so với BiLSTM [Bước 3 – + Phái sinh VN30F1M] (cùng tham số, cùng seed, cùng tập nến):
  (1) MAE trung bình trên Test thấp hơn;
  (2) Diebold-Mariano (sai số tuyệt đối, Newey-West) có p < 0.05 và mô hình mới có sai số nhỏ hơn;
  (3) MAE thấp hơn ở đa số (> một nửa) cửa sổ walk-forward.

BiLSTM (Bước 4 – + Tin tức (sentiment)) so với BiLSTM (Bước 3 – + Phái sinh VN30F1M): (1) MAE 2.1863 vs 2.1958 -> ĐẠT; (2) DM p = 0.0645 -> KHÔNG; (3) thắng 2/4 cửa sổ walk-forward -> KHÔNG.

KẾT LUẬN: Không khác biệt có ý nghĩa giữa [Bước 4 – + Tin tức (sentiment)] và [Bước 3 – + Phái sinh VN30F1M].
So với Naive: MAE BiLSTM 2.1863 vs Naive 2.2881, DM p = 0.0000 -> BiLSTM tốt hơn Naive có ý nghĩa.