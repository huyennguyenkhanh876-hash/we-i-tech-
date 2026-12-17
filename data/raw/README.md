# data/raw – dữ liệu gốc

Dữ liệu gốc, **không sửa tay**; mọi xử lý đều bằng script. Toàn bộ lấy từ nguồn công khai (API biểu đồ DNSE, CafeF),
không chứa dữ liệu từ dịch vụ trả phí như FiinPro. Quy ước chung: nến 5 phút, cột `Date` là **giờ bắt đầu nến**, giờ
Việt Nam.

| File | Nội dung | Dùng cho |
|---|---|---|
| `VN30_Spot_5m_Phase2_2023_2026.csv` | Chỉ số VN30, 03/01/2023–29/05/2026 (39.422 nến, 843 phiên) | Bước 1–5 |
| `VN30F1M_5m_Phase2_2023_2026.csv` | VN30F1M (hợp đồng tháng gần, nối liên tục), cùng giai đoạn, có `OpenInterest` | Bước 3–5 |
| `VN30_5m_DNSE_2026-04-01_2026-12-05.csv` | VN30 từ API DNSE (`scripts/m2_2_du_lieu/fetch_dnse_5m.py`) | Nối dài cho bước 5/5b |
| `VN30F1M_5m_DNSE_2026-04-01_2026-12-05.csv` | VN30F1M từ API DNSE, **không có `OpenInterest`** | Nối dài cho bước 5/5b |
| `VN30_5m_DNSE_2020-05-11_2026-12-05.csv` | Lịch sử VN30 dài nhất lấy được từ DNSE (`fetch_dnse_5m_history.py`) | Bộ dữ liệu [3], mô hình đa khung |
| `VN30F1M_5m_DNSE_2018-08-13_2026-12-05.csv` | Lịch sử VN30F1M dài nhất lấy được từ DNSE | Bộ dữ liệu [3], mô hình đa khung |
| `kiem_tra_DNSE_lich_su_2026-12-05.json` | Báo cáo kiểm tra hai file lịch sử trên (số nến, khoảng trống, đối chiếu) | Kiểm tra chất lượng |
| `VN30_Spot_5m_with_sentiment.csv` | Giá VN30 kèm 6 cột tình cảm Macro/Stock (trong phiên, phiên trước, số tin), đến 29/05/2026 | Bước 4 |

Đoạn trùng 01/04–29/05/2026 giữa file Phase2 và file DNSE khớp 100% Close/Volume, nên hai nguồn được nối bằng
`scripts/m2_2_du_lieu/build_extended_data.py` (kết quả ở `data/processed/`).

Tin tức và điểm FiNTA theo từng bài nằm ở [`data/sentiment/`](../sentiment/README.md). Toàn văn bài báo CafeF không
đưa lên repo.
