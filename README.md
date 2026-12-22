# VN30Forecast AI

Code, dữ liệu và kết quả của đề tài NCKH sinh viên **"Dự đoán chỉ số VN30 nhằm phục vụ cho các nhà đầu tư phái sinh
trên thị trường chứng khoán Việt Nam"** (chương trình We, I-tech Innovators 2026, Trường Công nghệ và Khoa học ứng
dụng, Trường Đại học Ngoại thương).

- **Bài báo:** *"Not the Model, Not the News: What Really Predicts Minute-Level VN30 Movements"*, đã nộp FJCAI 2027.

- **Web Demo:** https://vn30forecast-ai-ftu.streamlit.app
- **Hướng dẫn sử dụng web:** [`docs/huong_dan/Huong_dan_su_dung_web.pdf`](docs/huong_dan/Huong_dan_su_dung_web.pdf)
- **Bảng kết quả tổng hợp:** [`reports/ket_qua/tong_hop_ablation.md`](reports/ket_qua/tong_hop_ablation.md)

## Mục lục

1. [Đề tài hỏi gì và trả lời ra sao](#1-đề-tài-hỏi-gì-và-trả-lời-ra-sao)
2. [Repo theo môđun](#2-repo-theo-môđun)
3. [Cài đặt và chạy](#3-cài-đặt-và-chạy)
4. [Giao thức đánh giá](#4-giao-thức-đánh-giá)
5. [Cấu trúc thư mục](#5-cấu-trúc-thư-mục)
6. [Dữ liệu công khai](#6-dữ-liệu-công-khai)

---

## 1. Đề tài hỏi gì và trả lời ra sao

**Bài toán.** Cứ mỗi 5 phút, có dự báo được giá đóng cửa nến 5 phút kế tiếp của chỉ số VN30 tốt hơn cách đoán đơn
giản nhất không, và dự báo đó có giúp giao dịch hợp đồng tương lai VN30F1M có lãi không?

"Cách đoán đơn giản nhất" là **Naive**: giá 5 phút tới bằng giá hiện tại. Ở khung 5 phút giá biến động gần như ngẫu
nhiên nên Naive là mốc rất khó vượt; mọi kết quả đều so với Naive trước tiên. Mô hình dự báo **log-return** rồi đổi
ra giá, vì dự báo trực tiếp mức giá làm sai số trông nhỏ một cách giả tạo.

Năm câu hỏi nghiên cứu (CH1–CH5) dùng chung cho repo, báo cáo tổng hợp và bài báo (CH*k* = RQ*k* trong bài báo).

| Câu hỏi | So sánh | Bước (`configs/`) | Trả lời |
|---|---|---|---|
| **CH1 – Mô hình**: BiLSTM có tốt hơn mạng hồi quy đơn giản, mô hình cây và Naive? | Bước 1: Naive, ARIMA, RNN, LSTM, LSTM cùng số tham số, BiLSTM, LightGBM, Random Forest trên cùng 7 đầu vào | `1_so_sanh_mo_hinh`, `1b_hoc_may_ohlcv` | **Không.** BiLSTM không hơn LSTM; mọi mô hình học chỉ giảm MAE 1–2% so với Naive |
| **CH2 – Nhóm đầu vào**: thêm lần lượt chỉ báo kỹ thuật, phái sinh VN30F1M, tin tức có giúp? | Bước 2 so với 1 (kỹ thuật), bước 3 so với 2 (phái sinh), bước 4 so với 3 (tin tức); mô hình cây trên đầu vào bước 3 | `2_them_chi_bao_ky_thuat`, `3_them_phai_sinh`, `4_them_tin_tuc`, `3b_hoc_may_phai_sinh` | **Chỉ phái sinh giúp.** MAE giảm 3,41% so với bước 2 (4,14% so với Naive), đúng hướng 60,9%; chỉ báo kỹ thuật và tin tức không giúp; mô hình cây trên cùng đầu vào cho sai số tương đương |
| **CH3 – Giao dịch**: dự báo có thành lãi sau phí, trượt giá, thuế? | Bước 5, 5b: tín hiệu BUY/SELL/HOLD trên Test mới 01/06–04/12/2026, so với EMA 9/21, mua-giữ trong ngày, không giao dịch | `5_giao_dich_f1m`, `5b_giao_dich_f1m_lookback200` | **Chưa.** Dự báo tốt hơn Naive có ý nghĩa (MAE −2,8%) nhưng lợi thế nhỏ hơn chi phí: −0,76%, 2 lệnh |
| **CH4 – Khung dài hơn**: dự báo 30 và 60 phút có khác? | Bộ mô hình đa khung 5 / 30 / 60 phút (BiLSTM / PatchTST / TiDE), 66 phiên 03/09–04/12/2026 | `models/forecast/` | **Có lãi trên giao dịch giấy, chưa đủ để giao dịch thật.** 30 phút +3,36%, 60 phút +7,71% (5 phút −0,35%); khoảng tin cậy lãi ngày vẫn chứa 0, chủ yếu lệnh bán trong giai đoạn giảm |
| **CH5 – Lớp tín hiệu**: xác nhận chỉ báo và quản trị rủi ro có giúp? | Tín hiệu BiLSTM 5 phút + 4 chỉ báo, SL/TP theo ATR, so với tín hiệu thô, SMA, RSI, mua-giữ | `src/vn30/m2_6_trading/`, `data/module6/` | **Giúp về rủi ro.** +3,37% / 12 lệnh so với +1,03% / 19 lệnh của tín hiệu thô; thời gian giữ vị thế giảm một nửa |

### Các bước thực nghiệm (Bước 1–5b) là gì

"Bước" là tên các thí nghiệm trong `configs/`, `results/`, `reports/ket_qua/`; báo cáo tổng hợp dùng đúng các tên này
(Bảng 3 của báo cáo). Mỗi bước chỉ thay đổi **một** thứ so với bước làm mốc: hoặc thêm một nhóm đầu vào, hoặc giữ đầu
vào và đổi mô hình. "Đầu vào" (inputs) là mọi cột đưa vào mô hình dự báo; số trong ngoặc là số đầu vào.

| Bước | Thay đổi so với bước làm mốc | Đầu vào | Mô hình | CH | Trong bài báo |
|---|---|---|---|---|---|
| 1 | Mốc: so sánh mô hình trên cùng đầu vào giá | OHLCV + ngữ cảnh phiên (7) | Naive, ARIMA, RNN, LSTM, LSTM cùng số tham số, BiLSTM | CH1 | RQ1, Table II |
| 1b | Như bước 1, đổi sang mô hình cây | Như bước 1 (7) | LightGBM, Random Forest | CH1 | RQ1, Table II |
| 2 | Bước 1 + chỉ báo kỹ thuật (SMA, MACD, RSI, Ichimoku) | 19 | BiLSTM, tham số khóa từ bước 1 | CH2 | RQ2, Table III "+ Tech." |
| 3 | Bước 2 + phái sinh VN30F1M (lợi suất, basis, khối lượng, thay đổi OI, 2 cờ) | 25 | BiLSTM | CH2 | RQ2, Table III "+ Futures" |
| 3b | Như bước 3, đổi sang mô hình cây ("so sánh mô hình cây" trong báo cáo) | Như bước 3 (25) | LightGBM, Random Forest | CH2 | RQ2, Fig. 1b |
| 4 | Bước 3 + tình cảm tin tức FiNTA (vĩ mô / doanh nghiệp × trong phiên, phiên trước, số tin) | 31 | BiLSTM | CH2 | RQ2, Table III "+ News" |
| 5 | Huấn luyện lại BiLSTM trên dữ liệu mở rộng, giao dịch VN30F1M trên Test mới 01/06–04/12/2026, cửa sổ 24 nến; Random Forest chọn 13/24 đầu vào trên Train nhưng biến thể đủ 24 có MAE Val-ES thấp hơn nên được giữ | 24 (như bước 3, bỏ thay đổi OI) | BiLSTM | CH3 | RQ3, Table IV |
| 5b | Như bước 5, cửa sổ 200 nến (khoảng 4 phiên) được vượt qua ngày | 24 | BiLSTM | CH3 | Không đưa vào bài báo |
| Đa khung | Bộ mô hình chốt 5 / 30 / 60 phút; Random Forest chọn đầu vào trên Train (xem `models/README.md`) | 28 / 12 / 12, chỉ giá | BiLSTM / PatchTST / TiDE | CH4 | RQ4, Table V |
| Lớp tín hiệu | Tín hiệu BiLSTM 5 phút + xác nhận 4 chỉ báo, SL/TP theo ATR | – | – | CH5 | RQ5, Table VI |

Random Forest có **hai vai trò khác nhau**: là mô hình dự báo đối chứng ở bước 1b, 3b; là công cụ chọn đầu vào ở bước 5
và bộ đa khung.

**Kết luận một câu.** Ở khung 5 phút, **dữ liệu phái sinh VN30F1M là nguồn thông tin duy nhất làm dự báo VN30 tốt hơn
rõ rệt**, với mọi loại mô hình; kiến trúc phức tạp hơn, chỉ báo kỹ thuật và tin tức đều không giúp thêm, và lợi thế
này chưa đủ lớn để bù chi phí giao dịch.

**Mở rộng ngoài chuỗi ablation** (đánh giá trên 66 phiên 03/09–04/12/2026, giai đoạn cũng dùng để chọn mô hình nên
**không phải test độc lập**):

- Bộ mô hình đa khung (môđun [5]): BiLSTM 5 phút, PatchTST 30 phút, TiDE 60 phút; VN30 đúng hướng 59,5% / 56,0% / 55,4%.
- Tín hiệu có xác nhận 4 chỉ báo và SL/TP theo ATR (môđun [6], v1.1.0): +3,37%, 12 lệnh, tỷ lệ thắng 58,3%,
  Sharpe 1,83, Max DD −1,48%.

## 2. Repo theo môđun

Bộ hồ sơ của đề tài chia thành các môđun [1]–[8]. Repo chứa phần code và dữ liệu của [3]–[8]; [1] Báo cáo tổng hợp
và [2] Bài viết NCKH không nằm trong repo.

```mermaid
flowchart LR
    D["[3] Dữ liệu<br/>VN30, VN30F1M"] --> F["[5] Dự báo<br/>5m / 30m / 60m"]
    N["[4] Tình cảm<br/>tin tức FiNTA"] --> E
    D --> E["[7] Thực nghiệm<br/>bước 1 → 5b"]
    F --> T["[6] Tín hiệu<br/>& backtest"]
    T --> W["[8] Web Demo"]
    F --> W
    E --> W
```

| Môđun | Code | Dữ liệu / mô hình | Tài liệu |
|---|---|---|---|
| **[3] Dữ liệu nghiên cứu** | `src/vn30/m2_2_du_lieu/`, `scripts/m2_2_du_lieu/` | `data/raw/`, `data/processed/`, `data/live/` | [data/raw/README.md](data/raw/README.md) |
| **[4] Phân tích tình cảm tin tức** | `src/vn30/m2_3_tinh_cam/`, `notebooks/cafef_finta_sentiment.ipynb` | `data/sentiment/` | [data/sentiment/README.md](data/sentiment/README.md) |
| **[5] Mô hình dự báo VN30 đa khung** | `models/forecast/vn30_forecast_engine.py` | `models/forecast/{5m,30m,60m}/` | [models/README.md](models/README.md) |
| **[6] Tín hiệu giao dịch & backtest** | `src/vn30/m2_6_trading/` | `data/module6/` | [docs/module6/ALGORITHM.md](docs/module6/ALGORITHM.md) |
| **[7] Thực nghiệm và đánh giá** | `src/vn30/m2_4_du_bao/`, `src/vn30/m2_5_giao_dich/`, `scripts/run_*.py` | `configs/`, `results/`, `reports/`, `models/m2_5_bilstm_vn30_5m/` | [configs/README.md](configs/README.md), [results/README.md](results/README.md) |
| **[8] Web Demo** | `web_demo/streamlit_app.py`, `src/vn30/m2_6_web_demo/` | đọc từ các môđun trên | [web_demo/README.md](web_demo/README.md), [docs/huong_dan/](docs/huong_dan/README.md) |

Tên package trong `src/vn30/` theo mục của Thuyết minh (`m2_2` … `m2_6`) và được giữ nguyên để không làm hỏng Web Demo
đang chạy; bảng đối chiếu đầy đủ ở [src/vn30/README.md](src/vn30/README.md).

## 3. Cài đặt và chạy

Windows, PowerShell, đứng ở thư mục gốc repo:

```powershell
powershell -ExecutionPolicy Bypass -File .\setup.ps1          # tạo .venv, cài phụ thuộc, chạy test

# [8] Web Demo cục bộ (http://localhost:8501)
.venv\Scripts\streamlit.exe run web_demo\streamlit_app.py

# [3] Cập nhật dữ liệu live cho Web Demo (sau 14:50 mỗi ngày giao dịch)
.venv\Scripts\python.exe scripts\m2_2_du_lieu\update_live_data.py

# [7] Chuỗi ablation bước 1 → 4 + bảng tổng hợp
.venv\Scripts\python.exe scripts\run_ablation.py
.venv\Scripts\python.exe scripts\run_experiment.py --config configs\1b_hoc_may_ohlcv.yaml
.venv\Scripts\python.exe scripts\run_experiment.py --config configs\3b_hoc_may_phai_sinh.yaml
.venv\Scripts\python.exe scripts\run_ablation.py --chi-tong-hop

# [7] Bước 5: tín hiệu giao dịch + backtest + gói mô hình
.venv\Scripts\python.exe scripts\run_experiment.py --config configs\5_giao_dich_f1m.yaml

# Kiểm thử
.venv\Scripts\python.exe -m pytest -q
.venv\Scripts\python.exe scripts\web_check.py
```

Bước đã chạy xong được bỏ qua (chỉ lập lại bảng); lần chạy bị ngắt thì chạy lại đúng lệnh cũ để chạy tiếp. **Không**
thêm `--force-rerun-test`: cờ này xóa dự báo Test đã khóa. Danh sách đầy đủ các script: [scripts/README.md](scripts/README.md).

**Thời gian chạy** (full budget, GPU laptop): chuỗi 1 → 4 khoảng 7 giờ (bước 1 chiếm khoảng 5 giờ), bước 1b khoảng
30 phút, bước 3b khoảng 1,5 giờ (Random Forest chạy CPU), bước 5 khoảng 30 phút, bước 5b khoảng 1–1,5 giờ. Khi chạy
dài, cắm sạc và đặt *Power Options → Choose what closing the lid does → Plugged in: Do nothing*.

## 4. Giao thức đánh giá

Thiết kế **ablation**: mỗi bước chỉ thay đổi đúng một thứ so với bước trước (thêm một nhóm đặc trưng, hoặc giữ đặc
trưng và đổi mô hình như bước 1b/3b), mọi thứ khác giữ nguyên. Giao thức chung khai báo một lần trong
`configs/base.yaml`:

| Tiêu chí | Giá trị |
|---|---|
| Chia dữ liệu | Train 03/01/2023–30/06/2025 · Validation 07–12/2025 · Test 01/01–29/05/2026 (bước 5: Test mới 01/06–04/12/2026) |
| Tham số | Bước 1 chọn trên Validation bằng cùng một lưới cho mọi mô hình; bước 2–4 dùng đúng tham số BiLSTM đã khóa ở bước 1 |
| Ngân sách tính toán | Full: lưới 24 cấu hình (lookback 12/24/36 × hidden 32/64 × dropout 0,1/0,2 × lr 0,001/0,0005), tối đa 60 epoch |
| Seed | 2 seed khi chọn tham số; 5 seed khi chạy cuối, báo cáo trung bình ± độ lệch chuẩn |
| Độ bền | 4 cửa sổ walk-forward (mỗi quý) × 3 seed |
| Quy tắc kết luận | A tốt hơn B khi đạt **cả ba**: MAE Test thấp hơn · Diebold–Mariano p < 0,05 · thắng đa số cửa sổ walk-forward |

**Nguyên tắc**

1. Code viết một lần; mỗi bước chỉ khác file cấu hình. Pipeline tự dừng nếu hai bước được so sánh khác giao thức.
2. Dữ liệu gốc không sửa tay; mọi xử lý là script.
3. Kết quả không ghi đè: mỗi thiết kế một thư mục `results/<bước>/run_<dấu vân tay>/`.
4. **Test chỉ chạy một lần**: `results/<bước>/TEST_LOCK.json` khóa thiết kế; đổi thiết kế rồi chạy lại thì script dừng.
5. Mọi lựa chọn làm trên Train/Validation; bước 5 ghi lựa chọn vào `lua_chon_truoc_test.json` trước khi chấm Test.

**Độ vững.** Chuỗi 1 → 4 cũng đã chạy ở mức reduced (lưới 4 cấu hình, 30 epoch, 3 seed; `--budget reduced`). Ba kết
luận chính giữ nguyên ở cả hai mức; kết quả chính thức là mức full. Bảng mức reduced:
`reports/ket_qua/tong_hop_ablation_reduced.md`.

## 5. Cấu trúc thư mục

```
├── configs/                cấu hình từng bước thực nghiệm + base.yaml (giao thức chung)        [7]
├── data/
│   ├── raw/                dữ liệu gốc VN30, VN30F1M (không sửa tay)                           [3]
│   ├── processed/          dữ liệu nối dài cho bước 5 (đã khóa theo Test)                      [3]
│   ├── live/               nến mới cho Web Demo                                                [3]
│   ├── sentiment/          điểm FiNTA theo bài và đặc trưng tình cảm theo nến 5 phút           [4]
│   └── module6/            đầu vào của engine tín hiệu và backtest                             [6]
├── docs/
│   ├── huong_dan/          hướng dẫn sử dụng và báo cáo kỹ thuật Web Demo (PDF + LaTeX)       [8]
│   └── module6/            thuật toán tín hiệu và backtest                                     [6]
├── models/
│   ├── forecast/           bộ 3 mô hình 5m/30m/60m + engine suy luận                           [5]
│   └── m2_5_bilstm_vn30_5m/  gói 5 seed BiLSTM của bước 5                                      [7]
├── notebooks/              thu thập và chấm FiNTA [4]; xem kết quả, kiến trúc mô hình [7]
├── reports/                ket_qua/ (bảng từng bước + tổng hợp), figures/ (hình bài báo)       [7]
├── results/                lần chạy chính thức + TEST_LOCK                                     [7]
├── scripts/                lệnh chạy: tải dữ liệu, chạy thực nghiệm, kiểm thử web, báo cáo
├── src/vn30/               thư viện: m2_2 dữ liệu, m2_3 tình cảm, m2_4/m2_5 thực nghiệm,
│                           m2_6_trading tín hiệu & backtest, m2_6_web_demo Web Demo
├── tests/                  chống rò rỉ dữ liệu, giao thức ablation, khớp lệnh, dữ liệu live, Web Demo
└── web_demo/               điểm chạy Streamlit + requirements cho Streamlit Cloud              [8]
```

## 6. Dữ liệu công khai

Toàn bộ dữ liệu trong repo lấy từ nguồn công khai (API biểu đồ DNSE, CafeF), không có dữ liệu từ dịch vụ trả phí.

| Dữ liệu | Vị trí |
|---|---|
| Nến 5 phút VN30 và VN30F1M đã căn chỉnh (2023–12/2026; lịch sử DNSE từ 2018/2020) | `data/raw/`, `data/processed/` |
| Bộ tin công bố 38.604 bài: điểm FiNTA theo từng bài CafeF (tiêu đề, URL, thời điểm, xác suất 3 lớp, điểm) | `data/sentiment/cafef_news_finta_scores.csv` |
| Bộ tin 26.309 bài của bộ mô hình đa khung (điểm FiNTA, không toàn văn) | `data/sentiment/cafef_news_finta_26309_scores.csv` |
| 6 đầu vào tin tức của bước 4 (tính sẵn từ bộ 21.348 bài, 01/2023–05/2026) | `data/raw/VN30_Spot_5m_with_sentiment.csv` |
| 13 đặc trưng cảm xúc theo nến 5 phút, công bố để tái sử dụng (không dùng trong thí nghiệm nào) | `data/sentiment/sentiment_features_5m.csv` |
| Notebook thu thập và chấm điểm tin | `notebooks/cafef_finta_sentiment.ipynb` |
| Cấu hình, khóa Test, kết quả từng lần chạy | `configs/`, `results/`, `reports/ket_qua/` |

Toàn văn các bài tin CafeF không được phân phối lại trong repo. Toàn văn được cung cấp cho mục đích nghiên cứu và kiểm tra (kể cả các hội đồng đánh giá) khi liên hệ nhóm: ai cần chạy lại bước chấm điểm FiNTA, vui lòng gửi email cho chủ nhiệm đề tài **Nguyễn Khánh Huyền** (huyennguyenkhanh.876@gmail.com) để được cấp quyền truy cập (chi tiết: `data/sentiment/README.md`).
