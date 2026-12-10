# Web Demo – VN30Forecast AI (môđun 2.6)

Giao diện Streamlit cho kết quả bước 5: dự báo VN30 nến 5 phút, tín hiệu MUA / BÁN / ĐỨNG NGOÀI trên VN30F1M, hiệu quả
chiến lược và thông tin mô hình. Web Demo **không train lại**: nạp gói `models/m2_5_bilstm_vn30_5m/` và đọc kết quả trong
`results/5_giao_dich_f1m/`, nên số liệu khớp đúng paper (có test: `tests/test_web_demo.py`).

## Màn hình chính: Sàn giao dịch thử

Trang mặc định là một sàn giao dịch thử hợp đồng tương lai VN30F1M bằng **100 triệu tiền ảo**, có AI gợi ý bên cạnh:

- Chọn một phiên đã qua, bấm **▶ Phát**: thị trường chạy lại từng nến 5 phút (chọn tốc độ Chậm / Vừa / Nhanh), hoặc bấm **+5 phút**.
- Đặt lệnh **MUA** / **BÁN** / **Đóng vị thế**. Lệnh khớp ở giá mở của nến VN30F1M kế tiếp, cộng trượt giá 1 bước giá; mỗi
  lần khớp tính phí HNX 2.700 đ, phí môi giới 2.000 đ và thuế TNCN 0,1% × giá × 100.000 × 17% / 2 mỗi hợp đồng. Không
  tính phí VSDC theo lượt (chiến lược đóng vị thế trong ngày). Ký quỹ 17%. Cuối phiên tự đóng vị thế ở giá ATC.
- Thẻ **AI gợi ý** nói bằng tiền: lời dự kiến mỗi hợp đồng so với phí mua + bán; kèm "Vì sao AI nghĩ vậy?".
  Gợi ý chỉ hiện khi đồng hồ phát lại đã tới thời điểm AI ra quyết định, nên không lộ thông tin tương lai.
- Công tắc **Tự động làm theo AI**: lệnh của AI (đúng quy tắc bước 5) được đặt vào tài khoản của người dùng.
- Cuối phiên: so sánh kết quả của người dùng, của AI và của phương án đứng ngoài.
- Thẻ **Hiệu quả giao dịch** (mục 3.3 của Thuyết minh), cho người dùng và cho AI, cùng định nghĩa với `strategy.backtest`:
  - đường lãi/lỗ tích lũy (sau phí, thuế, trượt giá);
  - max drawdown: mức tụt sâu nhất của vốn so với đỉnh trước đó, tính trên từng nến;
  - tỷ lệ thắng: số lệnh (mở rồi đóng vị thế) có lãi sau phí / tổng số lệnh;
  - Sharpe ratio: "Phiên này" ước tính từ lợi suất mỗi 5 phút, quy năm; "Tất cả phiên đã chơi" tính theo ngày, quy năm
    (√252, như Daily_Sharpe của paper), chỉ hiện khi đã chơi ít nhất 5 phiên.
  - "Tất cả phiên đã chơi" là sổ giao dịch lưu trong trình duyệt (localStorage), cộng dồn kết quả các phiên đã chơi xong;
    kèm dòng tham chiếu chỉ số của AI trên toàn bộ Test (Bảng 4 của paper).
- Các phiên có dấu ★ là lúc AI ra tín hiệu MUA/BÁN (02/11/2026 và 03/12/2026 trên tập Test).
- **Dữ liệu thời gian thực:** app tự tải nến 5 phút mới của VN30 và VN30F1M từ API công khai của DNSE
  (`vn30.m2_2_du_lieu.live.update_live`): trong giờ giao dịch kiểm tra mỗi phút, ngoài giờ tối đa 15 phút một lần, chỉ khi
  dữ liệu đang thiếu nến. Lỗi mạng thì giữ dữ liệu đã lưu và báo trạng thái ở sidebar / đầu trang.
- **Phiên LIVE** (9:00–14:45, thứ Hai–thứ Sáu): đặt lệnh thử được ngay; lệnh khớp ở giá mở của nến VN30F1M kế tiếp khi
  nến đó xuất hiện. Lệnh lưu trong trình duyệt (localStorage), tải lại trang vẫn còn.
- Thử chế độ live ngoài giờ: đặt biến môi trường `VN30_DEMO_NOW="2026-12-04 10:32"` trước khi chạy Streamlit (giả lập
  thời điểm, chỉ dùng dữ liệu đã có, không gọi DNSE).

Kiểm tra: phiên 02/11/2026 bật "Tự động làm theo AI" cho −620.569 đ, đúng bằng lệnh trong paper (−630.769 đ) trừ đi
10.200 đ phí VSDC mà màn hình giao dịch thử không tính.

Màn hình được viết bằng HTML/JS (`src/vn30/m2_6_web_demo/assets/trade.html`, thư viện biểu đồ TradingView Lightweight
Charts 4.2 kèm sẵn trong `assets/`, giấy phép Apache 2.0) và nhúng vào Streamlit; dữ liệu mỗi phiên do
`engine.day_payload` chuẩn bị.

## Các trang kết quả nghiên cứu (menu "Kết quả nghiên cứu (cho hội đồng)")

| Trang | Nội dung |
|---|---|
| Tín hiệu AI theo từng thời điểm | Tín hiệu, thanh so sánh dự báo với ngưỡng chi phí, "Vì sao?", độ chính xác |
| Biểu đồ và lịch sử tín hiệu | Nến VN30 và VN30F1M trong phiên, đường dự báo, điểm có tín hiệu, bảng lịch sử, các lệnh đã đóng |
| Hiệu quả chiến lược | 100 triệu theo tín hiệu so với EMA 9/21, mua giữ trong ngày, đứng ngoài; công cụ thử giả định chi phí |
| Về mô hình | Ablation study, decision rule, timeline chia dữ liệu; chế độ chuyên gia có bảng đầy đủ |
| Thử với dữ liệu của bạn | Upload CSV nến 5 phút VN30 + VN30F1M, nhận dự báo và tín hiệu, tải kết quả |

## Chạy trên máy

```powershell
# từ thư mục gốc repo, trong .venv của nhóm
.venv\Scripts\python.exe -m pip install streamlit plotly
.venv\Scripts\streamlit.exe run web_demo\streamlit_app.py
```

Mở http://localhost:8501 (cần Streamlit ≥ 1.46 cho menu trên cùng). Lần đầu mất khoảng 10 giây để dựng đặc trưng và chạy mô hình cho giai đoạn từ 01/06/2026.

## Dữ liệu mới

- Nút **Tải nến mới từ DNSE** ở sidebar gọi `vn30.m2_2_du_lieu.live.update_live` (giống `scripts/m2_2_du_lieu/update_live_data.py`):
  chỉ nối nến mới vào `data/live/`, không sửa `data/processed/`.
- Trong giờ giao dịch (9:00–14:45, thứ Hai–thứ Sáu), trang Hôm nay tự kiểm tra mỗi 5 phút và tải nến mới nếu dữ liệu cũ hơn 10 phút.
- Không có mạng hoặc ngoài giờ: app chạy chế độ phát lại trên dữ liệu đã lưu.
- Nến sau 04/12/2026 được gắn nhãn "Ngoài giai đoạn kiểm định".

## Deploy lên Streamlit Community Cloud

1. Vào share.streamlit.io, đăng nhập bằng tài khoản GitHub có quyền với repo.
2. Create app → chọn repo, nhánh, **Main file path = `web_demo/streamlit_app.py`**.
3. Advanced settings → Python 3.11 hoặc 3.12.
4. Deploy. Cloud dùng `web_demo/requirements.txt` (torch bản CPU), không dùng `requirements.txt` ở gốc.

## Cấu trúc code

| File | Vai trò |
|---|---|
| `web_demo/streamlit_app.py` | Điểm chạy, khai báo các trang (menu trên cùng) |
| `src/vn30/m2_6_web_demo/engine.py` | Tính toán: nạp dữ liệu, đặc trưng, dự báo, tín hiệu, backtest (dùng lại code bước 5) |
| `src/vn30/m2_6_web_demo/ui.py` | Cache, sidebar, định dạng số kiểu Việt Nam, tooltip thuật ngữ |
| `src/vn30/m2_6_web_demo/views/` | Mỗi trang một file; `trade.py` là sàn giao dịch thử |
| `src/vn30/m2_6_web_demo/assets/` | `trade.html` (màn hình giao dịch) và thư viện biểu đồ |
| `.streamlit/config.toml` | Theme |

## Lưu ý

- Chi phí trong tín hiệu và số liệu mặc định đúng như paper hiện tại (gồm phí VSDC 2.550 đ mỗi lượt). Khi nhóm chạy lại
  bước 5 với chi phí đã sửa, chỉ cần xuất lại gói mô hình và kết quả; Web Demo đọc từ file nên không phải sửa code
  (trừ đường dẫn `RUN` trong `engine.py` nếu tên thư mục `run_*` thay đổi).
- Chưa có Stop-loss / Take-profit (mục 2.5.2 đang làm).
