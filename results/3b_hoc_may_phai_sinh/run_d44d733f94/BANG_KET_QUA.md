# Bảng kết quả – Bước 3b – Baseline học máy (+ phái sinh VN30F1M)

Bước 3b – Baseline học máy (+ phái sinh VN30F1M) — đặc trưng: ohlcv, context, technical, futures. Tập Test: 2026-01-01 đến trước 2026-05-30, 4,422 nến (không gồm nến đầu phiên), mọi mô hình chấm trên cùng tập nến. Học sâu: trung bình ± độ lệch chuẩn qua 5 seed (trung bình chỉ số, không phải trung bình dự báo). DA bỏ các nến giá không đổi. Δ = (MAE_mốc − MAE_mô hình) / MAE_mốc × 100%, dương là MAE giảm.

| Mô hình | Số seed | MAE | RMSE | MAPE (%) | DA (%) | Δ MAE so với Naive (%) | Ghi chú |
|---|---|---|---|---|---|---|---|
| Naive (giữ nguyên giá) | — (tất định) | 2.2881 | 3.2777 | 0.1160 | — | — | Mốc tham chiếu |
| BiLSTM (Bước 3 – + Phái sinh VN30F1M) | 5 | 2.1935 ± 0.0054 | 3.1260 ± 0.0050 | 0.1112 ± 0.0003 | 60.86 ± 0.34 | +4.14 | Mốc so sánh: BiLSTM bước 3 (cùng đặc trưng) |
| LightGBM | 5 | 2.1766 ± 0.0026 | 3.1191 ± 0.0013 | 0.1104 ± 0.0001 | 61.27 ± 0.26 | +4.87 | Baseline học máy; lookback36_num_leaves15_lr0.01 |
| Random Forest | 5 | 2.1887 ± 0.0010 | 3.1516 ± 0.0010 | 0.1110 ± 0.0001 | 60.61 ± 0.13 | +4.35 | Baseline học máy; lookback36_min_leaf50_max_features0.3 |

## Kết luận

QUY TẮC (chốt trước khi chạy Test): mô hình học máy A tốt hơn mô hình B khi đạt CẢ BA điều kiện:
  (1) MAE trung bình trên Test thấp hơn;
  (2) Diebold-Mariano (sai số tuyệt đối, Newey-West) có p < 0.05 và mô hình mới có sai số nhỏ hơn;
  (3) MAE thấp hơn ở đa số (> một nửa) cửa sổ walk-forward.

LightGBM so với Naive (giữ nguyên giá): (1) MAE 2.1766 vs 2.2881 -> ĐẠT; (2) DM p = 0.0000 -> ĐẠT; (3) thắng 4/4 cửa sổ walk-forward -> ĐẠT.
KẾT LUẬN: LightGBM tốt hơn Naive (giữ nguyên giá) (đạt cả ba điều kiện).

LightGBM so với BiLSTM (Bước 3 – + Phái sinh VN30F1M): (1) MAE 2.1766 vs 2.1935 -> ĐẠT; (2) DM p = 0.0784 -> KHÔNG; (3) thắng 2/4 cửa sổ walk-forward -> KHÔNG.
KẾT LUẬN: Không khác biệt có ý nghĩa giữa LightGBM và BiLSTM (Bước 3 – + Phái sinh VN30F1M).

Random Forest so với Naive (giữ nguyên giá): (1) MAE 2.1887 vs 2.2881 -> ĐẠT; (2) DM p = 0.0000 -> ĐẠT; (3) thắng 4/4 cửa sổ walk-forward -> ĐẠT.
KẾT LUẬN: Random Forest tốt hơn Naive (giữ nguyên giá) (đạt cả ba điều kiện).

Random Forest so với BiLSTM (Bước 3 – + Phái sinh VN30F1M): (1) MAE 2.1887 vs 2.1935 -> ĐẠT; (2) DM p = 0.7128 -> KHÔNG; (3) thắng 2/4 cửa sổ walk-forward -> KHÔNG.
KẾT LUẬN: Không khác biệt có ý nghĩa giữa Random Forest và BiLSTM (Bước 3 – + Phái sinh VN30F1M).
