# data/raw

Dữ liệu gốc, **không sửa tay**. Toàn bộ lấy từ nguồn công khai (giá VN30/VN30F1M, tin CafeF); không chứa dữ liệu
từ dịch vụ trả phí như FiinPro. Bản đầy đủ (gồm tin tức) lưu trên Drive của nhóm, mục [3].

| File | Nội dung | Dùng cho |
|---|---|---|
| VN30_Spot_5m_Phase2_2023_2026.csv | Chỉ số VN30, nến 5 phút, 03/01/2023–29/05/2026 (39.422 nến); Date = giờ bắt đầu nến | Bước 1–5 |
| VN30F1M_5m_Phase2_2023_2026.csv | VN30F1M (hợp đồng tháng gần, nối liên tục), nến 5 phút, có OpenInterest | Bước 3–5 |
| VN30_5m_DNSE_2026-04-01_2026-12-05.csv | VN30 nến 5 phút từ API biểu đồ DNSE (`scripts/m2_2_du_lieu/fetch_dnse_5m.py`) | Bước 5 (Test 06–12/2026) |
| VN30F1M_5m_DNSE_2026-04-01_2026-12-05.csv | VN30F1M nến 5 phút từ DNSE, **không có OpenInterest** | Bước 5 |
| cafef_financial_news.csv | Tin CafeF, 27.345 bài (08/2018–05/2026, không có 2020–2022) | Môđun 2.3 |
| VN30_Spot_5m_with_sentiment.csv | Giá VN30 5 phút kèm 6 cột tình cảm Macro/Stock (FiNTA), đến 29/05/2026 | Bước 4 |

Đoạn trùng 01/04–29/05/2026 giữa file Phase2 và file DNSE khớp 100% Close/Volume, nên hai nguồn được nối
bằng `scripts/m2_2_du_lieu/build_extended_data.py` (kết quả ở `data/processed/`).
