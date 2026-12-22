# Web Demo – VN30Forecast AI (môđun [8])

Bản đang chạy: https://vn30forecast-ai-ftu.streamlit.app · Hướng dẫn sử dụng: `docs/huong_dan/Huong_dan_su_dung_web.pdf`

Giao diện Streamlit cho ba nhóm kết quả: (i) bước 5 trên tập Test đã khóa (CH3 / RQ3): dự báo VN30 nến 5 phút, tín
hiệu MUA / BÁN / ĐỨNG NGOÀI trên VN30F1M, hiệu quả chiến lược; (ii) bộ mô hình đa khung 5/30/60 phút (CH4 / RQ4); (iii)
lớp tín hiệu có xác nhận 4 chỉ báo và SL/TP (CH5 / RQ5). Web Demo **không train lại**: nạp gói `models/m2_5_bilstm_vn30_5m/` và đọc kết quả trong
`results/5_giao_dich_f1m/`, nên số liệu khớp đúng paper (có test: `tests/test_web_demo.py`).

## Các trang

| Nhóm menu | Trang | Nội dung |
|---|---|---|
| Trang chủ | Tổng quan thị trường | Giá VN30 và VN30F1M mới nhất, mức tăng/giảm trong phiên, basis, dự báo mới nhất, biểu đồ 1 tháng (chuyển nhanh VN30 / VN30F1M / cả hai), điều hướng nhanh |
| Giao dịch thử | Sàn giao dịch thử | Sàn mô phỏng VN30F1M bằng 100 triệu tiền ảo, có AI gợi ý (xem phần dưới) |
| Phân tích và dự báo | Dữ liệu thị trường | Nến OHLC + khối lượng, lọc theo khoảng thời gian, chỉ báo SMA / RSI / MACD / Ichimoku, bảng dữ liệu lịch sử, nguồn và thời điểm cập nhật |
| | Dự báo VN30 (bài báo) | Giá trị hiện tại, khung 5 phút của mô hình bước 5, giá VN30 dự báo, biểu đồ dự báo, thời điểm ra quyết định, "Vì sao?" |
| | Dự báo đa khung (module 5) | Ba mô hình của module [5]: BiLSTM 5 phút, PatchTST 30 phút, TiDE 60 phút — mỗi khung một kiến trúc, đọc thẳng gói deployment đã khóa |
| | Tín hiệu giao dịch | Hướng Long / Short / Đứng ngoài, giá vào lệnh tham chiếu, giải thích tín hiệu, lịch sử tín hiệu, các lệnh đã đóng |
| | Hiệu năng mô hình | MAE / RMSE / MAPE / R² / đúng hướng, thực tế so với dự báo, sai số theo từng đoạn |
| Kết quả nghiên cứu | Tín hiệu và backtest (module 6) | Tín hiệu có xác nhận ≥ 3/4 chỉ báo và kế hoạch rủi ro (Entry/SL/TP/R:R); backtest 5 chiến lược; đối chiếu với module 5 |
| | Hiệu quả chiến lược | 100 triệu theo tín hiệu so với EMA 9/21, mua giữ trong ngày, đứng ngoài; công cụ thử giả định chi phí |
| | Về mô hình | Ablation study, decision rule, timeline chia dữ liệu |
| | Thử với dữ liệu của bạn | Upload CSV nến 5 phút VN30 + VN30F1M, nhận dự báo và tín hiệu |

## Màn hình "Sàn giao dịch thử"

Trang mặc định của nhóm "Giao dịch thử" là một sàn mô phỏng hợp đồng tương lai VN30F1M bằng **100 triệu tiền ảo**, có AI
gợi ý bên cạnh:

- Chọn một phiên đã qua, bấm **▶ Phát**: thị trường chạy lại từng nến 5 phút (tốc độ Chậm / Vừa / Nhanh), hoặc **+5 phút**.
- Đặt lệnh **MUA** / **BÁN** / **Đóng vị thế**. Lệnh khớp ở giá mở của nến VN30F1M kế tiếp, cộng trượt giá 1 bước giá; mỗi
  lần khớp tính phí HNX 2.700 đ, phí môi giới 2.000 đ và thuế TNCN 0,1% × giá × 100.000 × 17% / 2 mỗi hợp đồng. Không
  tính phí VSDC theo lượt (chiến lược đóng vị thế trong ngày). Ký quỹ 17%. Cuối phiên tự đóng vị thế ở giá ATC.
- Thẻ **AI gợi ý** nói bằng tiền: lời dự kiến mỗi hợp đồng so với phí mua + bán; kèm "Vì sao AI nghĩ vậy?". Gợi ý chỉ hiện
  khi đồng hồ phát lại đã tới thời điểm AI ra quyết định, nên không lộ thông tin tương lai.
- Công tắc **Tự động làm theo AI**. Cuối phiên: so sánh kết quả của người dùng, của AI và của phương án đứng ngoài.
- Thẻ **Hiệu quả giao dịch** cho cả người dùng và AI: lãi/lỗ tích lũy sau phí, max drawdown, tỷ lệ thắng, Sharpe.
  "Tất cả phiên đã chơi" là sổ giao dịch lưu trong trình duyệt (localStorage).
- Các phiên có dấu ★ là lúc AI ra tín hiệu MUA/BÁN (02/11/2026 và 03/12/2026 trên tập Test).
- **Dữ liệu thời gian thực:** app tự tải nến 5 phút mới của VN30 và VN30F1M từ API công khai của DNSE
  (`vn30.m2_2_du_lieu.live.update_live`): trong giờ giao dịch kiểm tra mỗi phút, ngoài giờ tối đa 15 phút một lần, chỉ khi
  dữ liệu đang thiếu nến. Lỗi mạng thì giữ dữ liệu đã lưu và báo trạng thái ở sidebar.
- **Phiên LIVE** (9:00–14:45, thứ Hai–thứ Sáu): đặt lệnh thử được ngay; lệnh khớp ở giá mở của nến VN30F1M kế tiếp khi
  nến đó xuất hiện.
- Thử chế độ live ngoài giờ: đặt `VN30_DEMO_NOW="2026-12-04 10:32"` trước khi chạy Streamlit.

Kiểm tra: phiên 02/11/2026 bật "Tự động làm theo AI" cho −620.569 đ, đúng bằng lệnh trong paper (−630.769 đ) trừ đi
10.200 đ phí VSDC mà màn hình giao dịch thử không tính. Chênh lệch này được ghi ngay dưới màn hình.

Màn hình giao dịch được viết bằng HTML/JS (`src/vn30/m2_6_web_demo/assets/trade.html`, thư viện TradingView Lightweight
Charts 4.2 kèm sẵn, giấy phép Apache 2.0) và nhúng vào Streamlit; dữ liệu mỗi phiên do `engine.day_payload` chuẩn bị.

## Bộ mô hình dự báo đa khung thống nhất (5m / 30m / 60m)

`models/forecast/` chứa đúng 3 mô hình đã chốt chạy trên **một engine duy nhất** (`vn30_forecast_engine.py`):
- `models/forecast/5m/`: **BiLSTM** (5 phút, 28 đầu vào giá & phái sinh, lookback 96)
- `models/forecast/30m/`: **PatchTST** (30 phút, 12 đầu vào giá & phái sinh, lookback 12)
- `models/forecast/60m/`: **TiDE** (60 phút, 12 đầu vào giá & phái sinh, lookback 12)

`src/vn30/m2_6_web_demo/forecast_models.py` chỉ **suy luận**: không train lại, không chỉnh tham số, không phụ thuộc tin tức trực tuyến (`price_only`), tự xử lý tương thích `SimpleImputer` giữa scikit-learn 1.6 và 1.9+ và cài stub `optuna`/`IPython` cho Streamlit Cloud.

## Tín hiệu và backtest (module [6])

`src/vn30/m2_6_trading/` chạy trực tiếp trên đầu ra của mô hình 5 phút chốt (`data/module6/5m_BiLSTM_signals.csv`), với hai bộ quy tắc:
- **Bản chốt v1.1.0 (mặc định; bộ quy tắc cuối của bài báo, RQ5, Table VI):** không mở lệnh sau 14:15, cooldown 2 nến sau Stop-loss, kiểm tra SL/TP theo High/Low VN30F1M → **+3,37% (+3.374.292 đ)**, 12 lệnh, tỷ lệ thắng 58,3%, Sharpe 1,83, MaxDD −1,48%.
- **Bộ quy tắc ban đầu** (bài báo nhắc để đối chiếu): không giới hạn giờ vào lệnh, không cooldown, SL/TP theo giá đóng cửa → **+2,66% (+2.656.319 đ)**, 13 lệnh, tỷ lệ thắng 61,5%, Sharpe 1,47, MaxDD −1,84%.

Ba điểm khác với chiến lược của bước 5 (RQ3, Table IV), được ghi ngay trên trang:

- Tín hiệu phải qua **xác nhận ≥ 3/4 chỉ báo** (RSI, MACD, SMA20/50, Ichimoku).
- Có **Stop-loss / Take-profit** theo ATR (SL 1,5×ATR, TP 3×ATR, rủi ro 1% vốn, tối đa 1 hợp đồng).
- Giai đoạn là **Val_Select 03/09–04/12/2026** (cửa sổ chọn mô hình, nên không phải kiểm tra độc lập), không phải
  tập Test đã khóa của bước 5.

## Những gì cố ý KHÔNG có trên web

Yêu cầu mô tả một số mục mà nghiên cứu chưa có kết quả. Web ghi rõ thay vì bịa số:

| Mục | Trạng thái |
|---|---|
| Dự báo 15 phút | Nghiên cứu không có khung 15 phút. Ba khung 5 / 30 / 60 phút của module 5 nằm ở trang riêng. |
| Chốt lời / stop-loss trên trang của bài báo | Bài báo đóng vị thế cuối phiên, không dùng SL/TP. Bản có SL/TP nằm ở trang module 6. |
| Tin tức dùng cho tín hiệu | Trang Tổng quan có hiển thị tin CafeF (RSS công khai) để tham khảo, nhưng mô hình không dùng tin tức: bài báo kết luận tin tức không cải thiện dự báo. |

## Quy ước hiển thị

- Giá chỉ số: 1 chữ số thập phân. Phần trăm: 2 chữ số. Số kiểu Việt Nam (dấu chấm ngăn nghìn, dấu phẩy thập phân).
- Tiền: mỗi trang dùng MỘT đơn vị, có ghi rõ trong nhãn cột/trục:
  - Trang Hiệu quả chiến lược kể chuyện "100 triệu còn bao nhiêu" → **triệu đồng** ở thẻ, biểu đồ và bảng.
  - Bảng lệnh đã đóng (trang Tín hiệu) và sổ giao dịch của sàn thử → **nghìn đồng** cho khoản lãi/lỗ,
    **VND** cho khoản lẻ từng lệnh (phí 2.000 đ) để đối chiếu được với Table IV của bài báo.
- Xanh = tăng / Mua, đỏ = giảm / Bán, xám = đứng ngoài.

## Chạy trên máy

```bash
.venv/bin/python -m streamlit run web_demo/streamlit_app.py
```

Mở http://localhost:8501. Lần đầu mất khoảng 10–30 giây để nạp mô hình và dựng đặc trưng cho giai đoạn từ 01/06/2026.

Kiểm thử: `.venv/bin/python -m pytest -q tests/test_web_demo.py`

## Deploy lên Streamlit Community Cloud

1. share.streamlit.io → Create app → chọn repo, nhánh, **Main file path = `web_demo/streamlit_app.py`**.
2. Advanced settings → Python 3.11.
3. Cloud dùng `web_demo/requirements.txt` (torch bản CPU), không dùng `requirements.txt` ở gốc.
4. **HTML nhúng** (`assets/trade.html`) được cache trong `st.cache_resource`; cache khoá theo mtime của tệp nên sửa tệp
   là tự nạp lại. Trước khi có khoá này, sửa `trade.html` rồi đẩy lên vẫn thấy bản cũ cho tới khi **Manage app → ⋮ →
   Reboot app** — lỗi đã gặp thật, nên giữ nguyên cơ chế khoá mtime.

## Cấu trúc code

| File | Vai trò |
|---|---|
| `web_demo/streamlit_app.py` | Điểm chạy, khai báo 11 trang theo 4 nhóm menu |
| `src/vn30/m2_6_web_demo/engine.py` | Nạp dữ liệu, đặc trưng, dự báo, tín hiệu, backtest (dùng lại code bước 5) |
| `src/vn30/m2_6_web_demo/analytics.py` | Chỉ số đánh giá (MAE/RMSE/MAPE/R²), giá mới nhất, chỉ báo kỹ thuật — đọc từ kết quả đã lưu |
| `src/vn30/m2_6_web_demo/ui.py` | Cache, sidebar, định dạng số, thẻ, chú giải thuật ngữ |
| `src/vn30/m2_6_web_demo/forecast_models.py`, `horizons.py` | Nạp bộ mô hình đa khung 5m/30m/60m (`models/forecast/`) |
| `src/vn30/m2_6_web_demo/module6.py` | Tín hiệu và backtest module [6] (gọi `src/vn30/m2_6_trading/`) |
| `src/vn30/m2_6_web_demo/news.py`, `news_section.py` | Tin CafeF qua RSS cho trang Tổng quan (chỉ để đọc) |
| `src/vn30/m2_6_web_demo/views/` | Mỗi trang một file: `overview`, `trade`, `charts`, `home`, `multi_horizon`, `signals`, `performance`, `strategy`, `module6`, `model`, `upload` |
| `src/vn30/m2_6_web_demo/assets/` | `trade.html` (màn hình giao dịch) và thư viện biểu đồ |

## Lưu ý

- Chi phí trong tín hiệu và số liệu mặc định đúng như paper hiện tại (gồm phí VSDC 2.550 đ mỗi lượt). Khi nhóm chạy lại
  bước 5 với chi phí đã sửa, chỉ cần xuất lại gói mô hình và kết quả; Web Demo đọc từ file nên không phải sửa code
  (trừ đường dẫn `RUN` trong `engine.py` nếu tên thư mục `run_*` thay đổi).
- Công cụ thử chi phí ở trang Hiệu quả chiến lược tính lại trên đúng dự báo đã lưu (không train lại, không chạy lại tập
  Test), nên có ngay mọi kết hợp phí môi giới 2.000 / 3.000 / 4.000 đ và vẫn khớp phân tích độ nhạy chi phí của bài báo (mục RQ3).
