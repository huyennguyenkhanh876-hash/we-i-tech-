# models

`m2_5_bilstm_vn30_5m/`: gói mô hình của bước 5 (môđun 2.5), đầu vào cho Web Demo (môđun 2.6).

- `bundle.json`: 24 đặc trưng đúng thứ tự, chuẩn hóa fit trên Train, tham số BiLSTM, calibration Spot→F1M, ngưỡng z,
  cấu hình chi phí.
- `seed0.pt` … `seed4.pt`: trọng số BiLSTM; dự báo = trung bình 5 seed.

```python
from vn30.m2_5_giao_dich.bundle import load_bundle, predict_logret, signal_from_logret
b = load_bundle("models/m2_5_bilstm_vn30_5m")
r_hat = predict_logret(b, window_raw)          # đặc trưng CHƯA chuẩn hóa của tối đa 24 nến gần nhất trong ngày
sig = signal_from_logret(b, r_hat, ref_price)  # +1 BUY / −1 SELL / 0 HOLD
```

Đã kiểm tra: dự báo từ gói khớp dự báo của pipeline (sai lệch ~1e-9).
