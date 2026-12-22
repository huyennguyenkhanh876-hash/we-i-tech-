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

## `cafef_news_finta_26309_scores.csv` – bộ tin của bộ mô hình đa khung

26.309 bài CafeF (08/2017–12/2026), toàn bộ chấm lại bằng FiNTA revision `719fab0`, fp32. Đây là đúng file tin mà
`models/forecast/vn30_forecast_engine.py` dùng cho nhánh "giá + cảm xúc" (RQ4), **đã bỏ các cột văn bản** (`content`,
`clean_content`, `full_text`, `segmented_text`, `abstract`) và cột đường dẫn nội bộ `master_source_file`. Cột
`scored_text_sha256` là mã băm của đúng văn bản đã chấm, để đối chiếu với bài gốc trên CafeF qua `url`.

Tính lại 8 đầu vào cảm xúc của bộ đa khung:

```python
E = forecast_models.load_engine()          # src/vn30/m2_6_web_demo/forecast_models.py
cfg = dict(revision=E.PINNED_REVISION, precision="fp32", delay_minutes=E.NEWS_DELAY_MIN)
news, audit = E.load_news("data/sentiment/cafef_news_finta_26309_scores.csv", cfg, "replay")
x = E.sentiment_frame(news, decision_times)   # SENT_DIR_1H ... SENT_COUNT_SURPRISE
```

Đã kiểm tra: 8 đầu vào tính từ file này **trùng khớp tuyệt đối** với khi tính từ file gốc có toàn văn, trên toàn bộ
75.495 nến VN30. Riêng quy trình đăng ký đầy đủ của engine (`register`) còn khóa mã băm của file gốc có toàn văn; file
gốc không công bố vì không phân phối lại nội dung bài báo.

### Toàn văn tin tức và chạy lại bước chấm điểm FiNTA

Repo không chứa toàn văn các bài tin CafeF (nội dung thuộc bản quyền của CafeF). Toàn văn được cung cấp cho mục đích
**nghiên cứu và kiểm tra** (kể cả các hội đồng đánh giá) khi liên hệ nhóm. Ai có nhu cầu chạy lại bước chấm điểm
FiNTA hoặc quy trình đăng ký đầy đủ của engine, vui lòng gửi email cho chủ nhiệm đề tài, **Nguyễn Khánh Huyền**
(huyennguyenkhanh.876@gmail.com), nêu rõ mục đích sử dụng, để được cấp quyền truy cập dữ liệu gốc.
## `sentiment_features_5m.csv` – đặc trưng theo nến 5 phút

75.495 nến VN30, 11/05/2020–04/12/2026, 13 đặc trưng cảm xúc. Tại thời điểm quyết định t chỉ dùng tin có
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

13 cột này được công bố để tái sử dụng; không thí nghiệm nào trong bài báo dùng trực tiếp file này.

## Ba bộ tin CafeF và vai trò của từng bộ

Cả ba bộ đều chấm điểm bằng FiNTA (mỗi bài → P(Bullish), P(Bearish), P(Uncertainty); điểm = P(Bullish) − P(Bearish)).

| Bộ tin | Số bài | Thuộc 01/2023–05/2026 | Dùng cho | Có trong repo |
|---|---:|---:|---|---|
| Bộ vòng đầu | 27.345 (08/2018–05/2026) | **21.348** | **Bước 4** (RQ2, Table III "+ News"): tạo 6 đầu vào tin tức Macro/Stock × (trong phiên, phiên trước, số tin). Đây là con số 21.348 trong bài báo. | Chỉ có 6 đầu vào đã tính sẵn: `data/raw/VN30_Spot_5m_with_sentiment.csv` |
| Bộ hợp nhất | 26.309 (08/2017–12/2026) | 10.121 | **Bộ đa khung** (RQ4): tạo 8 đầu vào cảm xúc (`SENT_NAMES` trong `models/forecast/vn30_forecast_engine.py`, độ trễ 30 phút) cho nhánh "giá + cảm xúc". Nhánh này không được chọn: ba mô hình chốt đều `price_only`. | Có: `cafef_news_finta_26309_scores.csv` (bỏ toàn văn) |
| **Bộ công bố** (thư mục này) | **38.604** (08/2017–12/2026) | 21.900 | Gộp các đợt thu thập và chấm lại toàn bộ bằng **một** phiên bản FiNTA (`719fab0`), kèm 13 đặc trưng theo nến 5 phút, để người khác kiểm tra và tái sử dụng. **Không dùng để tính bất kỳ con số nào** trong bài báo hay báo cáo, nên không làm thay đổi kết quả đã khóa. | Có |

Trong giai đoạn 01/2023–05/2026, bộ công bố chứa gần như toàn bộ bài của bộ vòng đầu (21.900 so với 21.348 bài).
