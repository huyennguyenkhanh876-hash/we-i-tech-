# models

Thư mục này chứa các gói mô hình đã chốt để suy luận trực tiếp (không huấn luyện lại):

## 1. Bộ mô hình dự báo đa khung thống nhất (`models/forecast/`)

Cả ba chân trời dự báo dùng chung **một động cơ duy nhất** (`models/forecast/vn30_forecast_engine.py`), chỉ dùng dữ liệu giá VN30 và phái sinh VN30F1M (`price_only`, không phụ thuộc nguồn tin tức trực tuyến):

| Thư mục | Khung dự báo | Kiến trúc | Đặc trưng | Lookback | Trạng thái cổng kiểm định |
|---|---|---|---|---:|---|
| `models/forecast/5m/` | **5 phút** ($h=1$) | **BiLSTM** | 28 (giá & phái sinh) | 96 | Dự báo chính (Cổng 2 chờ Forward Test) |
| `models/forecast/30m/` | **30 phút** ($h=6$) | **PatchTST** | 12 (giá & phái sinh) | 12 | Đạt Cổng 1 (Thử nghiệm / Paper-Trading) |
| `models/forecast/60m/` | **60 phút** ($h=12$) | **TiDE** | 12 (giá & phái sinh) | 12 | Đạt Cổng 1 (Thử nghiệm / Paper-Trading) |

Mỗi thư mục khung gồm đúng 5 tệp chuẩn:
- `model.joblib`: trọng số và bộ chuẩn hóa đã khóa.
- `config.json`: siêu tham số, ngưỡng chính sách (`cost_0`) và cấu hình chi phí.
- `features.csv`: danh sách đặc trưng theo đúng thứ tự đầu vào.
- `metrics.csv`: chỉ số đánh giá (MAE, RMSE, R², đúng hướng) trên giai đoạn `01/09–05/12/2026` (66 phiên).
- `meta.json`: thông tin tóm tắt & checksum SHA-256.

## 2. Gói mô hình nghiên cứu Bước 5 (`models/m2_5_bilstm_vn30_5m/`)

Gói 5 seed BiLSTM (24 đặc trưng, lookback 24) tái lập chính xác các bảng số liệu kiểm định Bước 5 trên tập Test độc lập `06–12/2026` trong báo cáo nghiên cứu.
