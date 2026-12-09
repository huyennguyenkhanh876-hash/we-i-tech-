# Web Demo – VN30Forecast AI (môđun 2.6)

Giao diện Streamlit cho kết quả bước 5: dự báo VN30 nến 5 phút, tín hiệu MUA / BÁN / ĐỨNG NGOÀI trên VN30F1M, hiệu quả
chiến lược và thông tin mô hình. Web Demo **không train lại**: nạp gói `models/m2_5_bilstm_vn30_5m/` và đọc kết quả trong
`results/5_giao_dich_f1m/`, nên số liệu khớp đúng paper (có test: `tests/test_web_demo.py`).

## 5 trang

| Trang | Nội dung |
|---|---|
| Hôm nay | Tín hiệu cho nến kế tiếp, thanh so sánh dự báo với ngưỡng chi phí, "Vì sao?", độ chính xác. Ngoài giờ giao dịch: chọn phiên và thời điểm để phát lại |
| Biểu đồ và lịch sử tín hiệu | Nến VN30 và VN30F1M trong phiên, đường dự báo, điểm có tín hiệu, bảng lịch sử, các lệnh đã đóng |
| Hiệu quả chiến lược | 100 triệu theo tín hiệu so với EMA 9/21, mua giữ trong ngày, đứng ngoài; công cụ thử giả định chi phí (thuế, trượt giá, phí môi giới, phí VSDC, phí ký quỹ) |
| Về mô hình | Ablation study, decision rule, timeline chia dữ liệu; chế độ chuyên gia có bảng đầy đủ |
| Thử với dữ liệu của bạn | Upload CSV nến 5 phút VN30 + VN30F1M, nhận dự báo và tín hiệu, tải kết quả |

Công tắc **Chế độ chuyên gia** ở sidebar hiện thêm số liệu kỹ thuật cho hội đồng.

## Chạy trên máy

```powershell
# từ thư mục gốc repo, trong .venv của nhóm
.venv\Scripts\python.exe -m pip install streamlit plotly
.venv\Scripts\streamlit.exe run web_demo\streamlit_app.py
```

Mở http://localhost:8501. Lần đầu mất khoảng 10 giây để dựng đặc trưng và chạy mô hình cho giai đoạn từ 01/06/2026.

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
| `web_demo/streamlit_app.py` | Điểm chạy, khai báo 5 trang |
| `src/vn30/m2_6_web_demo/engine.py` | Tính toán: nạp dữ liệu, đặc trưng, dự báo, tín hiệu, backtest (dùng lại code bước 5) |
| `src/vn30/m2_6_web_demo/ui.py` | Cache, sidebar, định dạng số kiểu Việt Nam, tooltip thuật ngữ |
| `src/vn30/m2_6_web_demo/views/` | Mỗi trang một file |
| `.streamlit/config.toml` | Theme |

## Lưu ý

- Chi phí trong tín hiệu và số liệu mặc định đúng như paper hiện tại (gồm phí VSDC 2.550 đ mỗi lượt). Khi nhóm chạy lại
  bước 5 với chi phí đã sửa, chỉ cần xuất lại gói mô hình và kết quả; Web Demo đọc từ file nên không phải sửa code
  (trừ đường dẫn `RUN` trong `engine.py` nếu tên thư mục `run_*` thay đổi).
- Chưa có Stop-loss / Take-profit (mục 2.5.2 đang làm).
