# AGENTS.md — hướng dẫn cho agent làm việc trong repo này

## Sản phẩm
- Web demo: Streamlit, entry `web_demo/streamlit_app.py`, code ở `src/vn30/m2_6_web_demo/`.
- App công khai: https://vn30forecast-ai-ftu.streamlit.app — deploy từ repo `huyennguyenkhanh876-hash/we-i-tech-`,
  nhánh `web-demo` (và `main`, hai nhánh giữ cùng commit). Không có API key nào trong code.
- Tài liệu hướng dẫn: LaTeX ở `docs/huong_dan/` (biên dịch bằng `xelatex` 2 lần).
- Repo có một tệp LFS 164 MB (`data/raw/cafef_financial_news.csv`) → clone chậm, đừng checkout lại nhiều lần.

## Kiểm thử: AppTest trước, trình duyệt sau (quan trọng nhất)
```bash
.venv/bin/python scripts/web_check.py            # 11 trang + số liệu chốt, ~15 giây
.venv/bin/python scripts/web_check.py --only perf module6
.venv/bin/python -m pytest -q tests              # 55 test
```
- **Đừng** dùng trình duyệt để kiểm logic. Mỗi lệnh điều khiển trình duyệt thật tốn 0,5–3 giây/vòng, và mỗi
  `navigate` mở **session Streamlit mới** → nạp lại model 3–10 giây. AppTest chạy trong tiến trình: trang đầu
  ~3 giây, các trang sau 0,1–0,6 giây.
- Dùng trình duyệt **chỉ** cho: bố cục thật, bề rộng 390 px, iframe của sàn giao dịch (`st.iframe` — AppTest
  không thấy nội dung bên trong), và ảnh chụp cho tài liệu.
- Giữ **một tab**, điều hướng bằng click trong app thay vì `navigate` từng trang.
- `wait_for` phải chờ **chữ đặc thù của trang** ("Hiệu năng mô hình"), không chờ chữ có sẵn trong khung
  ("VN30Forecast").
- **Không dùng `screenshot` làm đồng hồ chờ.** Timeout để 5–10 giây cho lệnh thường, chỉ 180 giây ở bước nạp model.
- Gộp nhiều bước vào một chương trình `execute` (đặt kích thước + chờ + đo + chụp) để giảm số vòng gọi.

## Chú thích ảnh cho tài liệu
- Toạ độ **phải đo**, không đoán: `getBoundingClientRect()` của đúng thành phần Streamlit
  (`stSelectbox`, `stDateInput`, `stMultiSelect`, `stMetric`, `stExpander`, `stSlider`, `[role=radiogroup]`,
  `stFileUploader`), đo trong cùng phiên chụp ảnh, lưu vào `rects.json`.
- Ảnh chụp khung app 1200×1700 (`selector: iframe[title="streamlitApp"]`), rồi vẽ khoanh đỏ + số giữa vòng.
- Mỗi ảnh có dòng "Khoanh đỏ: (1) …, (2) …" ngay dưới trong `.tex` để người đọc không phải đoán.

## Streamlit Cloud — hai cái bẫy đã gặp thật
1. **Sửa `assets/trade.html` mà trang không đổi**: HTML nhúng nằm trong `st.cache_resource` (`views/trade.py`
   khoá cache theo mtime tệp — giữ cơ chế này). Nếu vẫn cũ: Manage app → ⋮ → **Reboot app**.
2. **Push xong app vẫn chạy bản cũ**: Cloud đôi khi không kéo code. Kiểm bằng dấu hiệu cụ thể trong DOM
   (ví dụ `calc(100vw - 20px)` trong HTML sàn), nếu thiếu thì **Reboot app**.

## Nạp gói mô hình module 5 (`models/v12/*/winner_bundle.joblib`)
- Bundle pickle bằng scikit-learn 1.6.1; môi trường chạy 1.9.1 → `SimpleImputer` đổi `_fill_dtype` →
  `_fit_dtype`. `v12.py` khôi phục dtype sau khi nạp; giữ nguyên, đừng bỏ.
- Engine của nhóm `import optuna` và `from IPython.display import display`; web chỉ suy luận nên `v12.py`
  cài stub. Thiếu stub → ModuleNotFoundError khi mở trang.
- `scikit-learn` bắt buộc có trong `web_demo/requirements.txt`.

## Số liệu chốt (nếu lệch là đã có thay đổi dữ liệu/kết quả)
| Nguồn | Con số |
|---|---|
| Bài báo (bước 5), Test 06–12/2026 | MAE 1,5969 · RMSE 2,1962 · MAPE 8,4114% · R² 0,0586 · đúng hướng 59,43% · P&L −759.511 đ (2 lệnh) |
| Module 5 (Val_Select) | đúng hướng 59,80 / 54,96 / 53,10% · hiệu năng kỳ vọng/khung |
| Module 6 (Val_Select 03/09–04/12/2026) | AI + xác nhận: +0,87%, 8 lệnh, 868.454,85 đ · tái lập module 5: +1.461.234 đ, 22 lệnh |

Ba nguồn này **khác nhau về bản chất** (giai đoạn, quy tắc SL/TP) — mọi trang phải ghi rõ nguồn, không trộn.

## Drive (thư mục [8] Web demo)
- Dùng URL trực tiếp `drive.google.com/drive/folders/<id>` thay vì bấm breadcrumb.
- Upload nhiều tệp trong **một** lệnh; muốn thay cả thư mục thì xoá thư mục rồi tạo lại, đừng xoá từng tệp.
- Tài liệu hướng dẫn để ở thư mục riêng `Huong_dan_su_dung/`, không trộn vào thư mục source code.

## Viết test UI
- `_text()` trong test phải gom cả `st.info/warning/success/error` **và nhãn widget** — nhãn selectbox/slider
  không nằm trong markdown nên dễ báo fail sai.
- Trang dùng `st.iframe` (sàn giao dịch) không kiểm được bằng AppTest; kiểm bằng trình duyệt.
