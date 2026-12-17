# data/sentiment – điểm tình cảm tin tức (môđun [4])

Điểm tình cảm FiNTA của tin CafeF, ở hai mức: từng bài và từng nến 5 phút. **Không có toàn văn bài báo**: chỉ có
tiêu đề, đường dẫn gốc, thời điểm và điểm số. Notebook thu thập và chấm điểm:
[`notebooks/cafef_finta_sentiment.ipynb`](../../notebooks/cafef_finta_sentiment.ipynb).

## `cafef_news_finta_scores.csv` – điểm theo từng bài

38.604 bài CafeF, 10/08/2017–04/12/2026 (21.900 bài trong 01/2023–05/2026), chấm bằng FiNTA (PhoBERT-base-v2
fine-tune cho tin tài chính tiếng Việt), revision `719fab0`.

| Cột | Ý nghĩa |
|---|---|
| `article_key` | Mã bài, duy nhất |
| `source` | Nguồn (`cafef`) |
| `published_at` | Thời điểm đăng (giờ Việt Nam) |
| `available_at` | Thời điểm bài được phép dùng làm đặc trưng (đăng + độ trễ), chống nhìn trộm tương lai |
| `title`, `url` | Tiêu đề và đường dẫn gốc trên CafeF |
| `field` | Nhóm tin: `macro` (vĩ mô/thị trường chung), `stock` (doanh nghiệp) hoặc ngành |
| `vn30_ticker`, `tickers_vn30`, `dominant_ticker` | Mã VN30 được nhắc tới (nếu có) |
| `finta_p_bullish`, `finta_p_bearish`, `finta_p_uncertainty` | Xác suất ba lớp của FiNTA |
| `finta_sentiment_label` | Lớp có xác suất cao nhất |
| `finta_sentiment_score` | Điểm tình cảm = P(Bullish) − P(Bearish), trong [−1, 1] |
| `finta_revision` | Commit của mô hình FiNTA đã dùng |

## `sentiment_features_5m.csv` – đặc trưng theo nến 5 phút

75.495 nến VN30, 11/05/2020–04/12/2026, 13 đặc trưng ứng viên. Tại thời điểm quyết định t chỉ dùng tin có
`available_at` < t; mỗi bài được gán trọng số theo độ mới, trung bình của exp(−tuổi/τ) với τ ∈ {5, 15, 30, 60, 120}
phút.

| Cột | Ý nghĩa |
|---|---|
| `Bar_Start`, `Decision_Time`, `TradeDate` | Giờ bắt đầu nến, thời điểm ra quyết định (nến vừa đóng), ngày giao dịch |
| `sentiment_direction_current_4h`, `sentiment_direction_previous_4h` | Hướng tình cảm có trọng số trong [t−4h, t) và [t−8h, t−4h) |
| `sentiment_surprise` | Hiệu của hai cột trên: thay đổi hướng tình cảm |
| `sentiment_direction_1h`, `_2h`, `_6h`, `_8h` | Hướng tình cảm có trọng số trên cửa sổ 1/2/6/8 giờ |
| `sentiment_intensity_4h`, `sentiment_uncertainty_4h` | Độ mạnh và mức bất định (P(Uncertainty)) của tin trong 4 giờ |
| `sentiment_news_count_4h`, `sentiment_count_surprise` | Số tin trong 4 giờ và mức đột biến số tin |
| `sentiment_macro_4h`, `sentiment_stock_4h` | Hướng tình cảm tách riêng tin vĩ mô và tin doanh nghiệp |

13 cột này là ứng viên cho bước chọn đặc trưng bằng Random Forest khi xây bộ mô hình đa khung. Bộ ba mô hình chốt ở
`models/forecast/` không giữ đặc trưng tin tức nào (cả ba đều `price_only`).

## Quan hệ với các thí nghiệm

- **Bước 4** (ablation, `configs/4_them_tin_tuc.yaml`) dùng 6 cột Macro/Stock trong
  `data/raw/VN30_Spot_5m_with_sentiment.csv`, tạo từ bộ tin CafeF 2023–05/2026 của vòng đầu.
- Hai file ở đây là bộ chấm điểm lại đầy đủ hơn (thêm tin đến 12/2026, revision `719fab0`), dùng cho bộ dữ liệu
  [3]/[4] trên Drive và các thử nghiệm sau. Chúng không thay đổi kết quả đã khóa của bước 4.
