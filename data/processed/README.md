# data/processed

Dữ liệu tạo ra bằng script, có thể tạo lại. Hai file `_ext.csv` được đưa lên git và **không được sửa**: Test của bước 5/5b đã khóa theo đúng nội dung của chúng. Dữ liệu mới cho Web Demo nối vào `data/live/` (xem README ở đó).

| File | Tạo bằng | Dùng cho |
|---|---|---|
| VN30_Spot_5m_2023_2026_ext.csv | `scripts/m2_2_du_lieu/build_extended_data.py` | Bước 5 |
| VN30F1M_5m_2023_2026_ext.csv | `scripts/m2_2_du_lieu/build_extended_data.py` (OI trống từ 01/06/2026) | Bước 5 |
| features_eX.csv (+ mô tả, tương quan) | `scripts/m2_2_du_lieu/export_features.py --all` | Thống kê mô tả cho báo cáo |
