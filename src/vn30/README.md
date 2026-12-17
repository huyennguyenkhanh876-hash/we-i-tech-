# src/vn30 – thư viện của dự án

Tên package đặt theo mục của Thuyết minh (`m2_2` … `m2_6`). Bảng dưới đối chiếu với số môđun [3]–[8] của bộ hồ sơ.
Tên package giữ nguyên để không làm hỏng Web Demo đang chạy.

| Package | Môđun | Nội dung chính |
|---|---|---|
| `config.py`, `utils.py` | chung | Đọc cấu hình YAML, kiểm tra giao thức giữa các bước, tiện ích chung |
| `m2_2_du_lieu/` | [3] Dữ liệu | `data.py` (đọc nến, chia tập theo ngày, cửa sổ trượt, chuẩn hóa fit trên Train), `features/` (OHLCV, ngữ cảnh phiên, chỉ báo kỹ thuật, phái sinh), `dnse.py` (API DNSE), `live.py` (dữ liệu live) |
| `m2_3_tinh_cam/` | [4] Tình cảm tin tức | `sentiment.py`: đọc 6 cột tình cảm theo nến cho bước 4. Thu thập và chấm FiNTA: `notebooks/cafef_finta_sentiment.ipynb` |
| `m2_4_du_bao/` | [7] Thực nghiệm (bước 1–4) | `models.py`, `train.py`, `arima.py`, `tree_models.py`: mô hình; `pipeline.py`: chọn tham số, nhiều seed, TEST_LOCK, walk-forward; `metrics.py`, `stats_tests.py`, `report.py`: chỉ số, Diebold–Mariano, bảng; `feature_selection.py`: chọn đặc trưng bằng Random Forest cho bước 5 |
| `m2_5_giao_dich/` | [7] Thực nghiệm (bước 5/5b) | `strategy.py`: tín hiệu có ngưỡng chi phí, backtest, kiểm định hoán vị; `trading_pipeline.py`: bước 5; `bundle.py`: đóng gói mô hình |
| `m2_6_trading/` | [6] Tín hiệu & backtest | Xác nhận 4 chỉ báo, SL/TP theo ATR, backtest 5 chiến lược. Xem `docs/module6/ALGORITHM.md` |
| `m2_6_web_demo/` | [8] Web Demo | `engine.py` (tính toán, test được không cần Streamlit), `forecast_models.py` (nạp mô hình đa khung [5]), `module6.py`, `ui.py`, `views/` (11 trang), `assets/` |

Mô hình đa khung của môđun [5] nằm ở `models/forecast/` (gồm cả engine suy luận `vn30_forecast_engine.py`).

Dùng trong notebook hoặc script:

```python
import sys; sys.path.insert(0, "src")
from vn30.m2_2_du_lieu.data import load_prices
df = load_prices("data/raw/VN30_Spot_5m_Phase2_2023_2026.csv")
```
