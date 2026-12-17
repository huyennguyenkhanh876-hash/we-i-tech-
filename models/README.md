# models – gói mô hình đã chốt

Các gói ở đây chỉ dùng để **suy luận**: không huấn luyện lại, không chỉnh tham số. Web Demo nạp trực tiếp từ thư mục này.

## 1. Bộ mô hình dự báo đa khung (`forecast/`) – môđun [5]

Ba khung dự báo dùng chung **một engine** (`forecast/vn30_forecast_engine.py`) và chỉ dùng giá VN30 + phái sinh
VN30F1M (`price_only`, không cần nguồn tin tức trực tuyến).

| Thư mục | Khung | Kiến trúc | Đặc trưng | Lookback | VN30 đúng hướng | MAE (điểm) |
|---|---|---|---:|---:|---:|---:|
| `forecast/5m/` | 5 phút (h = 1) | BiLSTM | 28 | 96 | 59,48% | 1,5326 |
| `forecast/30m/` | 30 phút (h = 6) | PatchTST | 12 | 12 | 56,01% | 3,8977 |
| `forecast/60m/` | 60 phút (h = 12) | TiDE | 12 | 12 | 55,41% | 5,3537 |

Số liệu đánh giá trên 66 phiên **03/09–04/12/2026**. Giai đoạn này cũng được dùng để chọn mô hình, nên **không phải
test độc lập**.

Mỗi thư mục khung có đúng 6 tệp:

| Tệp | Nội dung |
|---|---|
| `model.joblib` | Trọng số và bộ chuẩn hóa đã khóa |
| `config.json` | Siêu tham số, ngưỡng chính sách (`cost_0`), cấu hình chi phí |
| `features.csv` | Danh sách đặc trưng theo đúng thứ tự đầu vào, kèm công thức và lý do chọn |
| `metrics.csv` | MAE, RMSE, R², tỷ lệ đúng hướng cho VN30 và VN30F1M |
| `trading_metrics.json` | Kết quả giao dịch theo tín hiệu thô của khung |
| `meta.json` | Tóm tắt và checksum SHA-256 |

`models/horizons.json` khai báo ba khung cho Web Demo.

## 2. Gói BiLSTM của bước 5 (`m2_5_bilstm_vn30_5m/`) – thực nghiệm [7]

5 seed BiLSTM (24 đặc trưng, lookback 24) của `configs/5_giao_dich_f1m.yaml`, tái lập đúng bảng kết quả bước 5 trên
Test độc lập 01/06–04/12/2026. Gồm `seed0.pt`…`seed4.pt` và `bundle.json` (chuẩn hóa, danh sách đặc trưng,
calibration, ngưỡng z). Tạo bằng `src/vn30/m2_5_giao_dich/bundle.py`.
