# Bảng kết quả – Bước 1b – Baseline học máy (giá OHLCV)

Bước 1b – Baseline học máy (giá OHLCV) — đặc trưng: ohlcv, context. Tập Test: 2026-01-01 đến trước 2026-05-30, 4,422 nến (không gồm nến đầu phiên), mọi mô hình chấm trên cùng tập nến. Học sâu: trung bình ± độ lệch chuẩn qua 5 seed (trung bình chỉ số, không phải trung bình dự báo). DA bỏ các nến giá không đổi. Δ = (MAE_mốc − MAE_mô hình) / MAE_mốc × 100%, dương là MAE giảm.

| Mô hình | Số seed | MAE | RMSE | MAPE (%) | DA (%) | Δ MAE so với Naive (%) | Ghi chú |
|---|---|---|---|---|---|---|---|
| Naive (giữ nguyên giá) | — (tất định) | 2.2881 | 3.2777 | 0.1160 | — | — | Mốc tham chiếu |
| BiLSTM (Bước 1 – So sánh mô hình (giá OHLCV)) | 5 | 2.2648 ± 0.0032 | 3.2617 ± 0.0092 | 0.1148 ± 0.0002 | 56.71 ± 0.32 | +1.02 | Mốc so sánh: BiLSTM bước 1 (cùng đặc trưng) |
| LightGBM | 5 | 2.2474 ± 0.0010 | 3.2325 ± 0.0006 | 0.1140 ± 0.0000 | 56.49 ± 0.07 | +1.78 | Baseline học máy; lookback36_num_leaves15_lr0.01 |
| Random Forest | 5 | 2.2471 ± 0.0020 | 3.2336 ± 0.0018 | 0.1140 ± 0.0001 | 56.56 ± 0.17 | +1.79 | Baseline học máy; lookback36_min_leaf50_max_features0.3 |

## Kết luận

QUY TẮC (chốt trước khi chạy Test): mô hình học máy A tốt hơn mô hình B khi đạt CẢ BA điều kiện:
  (1) MAE trung bình trên Test thấp hơn;
  (2) Diebold-Mariano (sai số tuyệt đối, Newey-West) có p < 0.05 và mô hình mới có sai số nhỏ hơn;
  (3) MAE thấp hơn ở đa số (> một nửa) cửa sổ walk-forward.

LightGBM so với Naive (giữ nguyên giá): (1) MAE 2.2474 vs 2.2881 -> ĐẠT; (2) DM p = 0.0000 -> ĐẠT; (3) thắng 4/4 cửa sổ walk-forward -> ĐẠT.
KẾT LUẬN: LightGBM tốt hơn Naive (giữ nguyên giá) (đạt cả ba điều kiện).

LightGBM so với BiLSTM (Bước 1 – So sánh mô hình (giá OHLCV)): (1) MAE 2.2474 vs 2.2648 -> ĐẠT; (2) DM p = 0.0516 -> KHÔNG; (3) thắng 2/4 cửa sổ walk-forward -> KHÔNG.
KẾT LUẬN: Không khác biệt có ý nghĩa giữa LightGBM và BiLSTM (Bước 1 – So sánh mô hình (giá OHLCV)).

Random Forest so với Naive (giữ nguyên giá): (1) MAE 2.2471 vs 2.2881 -> ĐẠT; (2) DM p = 0.0000 -> ĐẠT; (3) thắng 4/4 cửa sổ walk-forward -> ĐẠT.
KẾT LUẬN: Random Forest tốt hơn Naive (giữ nguyên giá) (đạt cả ba điều kiện).

Random Forest so với BiLSTM (Bước 1 – So sánh mô hình (giá OHLCV)): (1) MAE 2.2471 vs 2.2648 -> ĐẠT; (2) DM p = 0.0498 -> ĐẠT; (3) thắng 1/4 cửa sổ walk-forward -> KHÔNG.
KẾT LUẬN: Không khác biệt có ý nghĩa giữa Random Forest và BiLSTM (Bước 1 – So sánh mô hình (giá OHLCV)).
