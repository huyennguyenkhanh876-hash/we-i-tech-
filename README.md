# we-i-tech / VN30Forecast AI

Code của đề tài NCKH sinh viên **"Dự đoán chỉ số VN30 nhằm phục vụ cho các nhà đầu tư phái sinh trên thị trường chứng
khoán Việt Nam"** (chương trình We, I-tech Innovators 2026, Trường Công nghệ và Khoa học Ứng dụng – ĐH Ngoại thương).

> **Mới đọc lần đầu?** Đọc phần "Đọc nhanh" ngay dưới đây (khoảng 5 phút) để biết đề tài hỏi gì, thí nghiệm nào trả
> lời câu hỏi nào, và kết quả ra sao. Các phần sau là chi tiết kỹ thuật, cách chạy và cấu trúc code.

## Đọc nhanh

### 1. Bài toán

Nhà đầu tư hợp đồng tương lai VN30 (VN30F1M) thường mua bán trong ngày. Đề tài đặt câu hỏi: **cứ mỗi 5 phút, có dự
báo được giá đóng cửa của cây nến 5 phút tiếp theo của chỉ số VN30 tốt hơn cách đoán đơn giản nhất không, và dự báo đó
có giúp giao dịch có lãi không?**

"Cách đoán đơn giản nhất" là **Naive**: đoán giá 5 phút tới bằng đúng giá hiện tại. Nghe thì ngây thơ, nhưng ở khung
5 phút giá biến động gần như ngẫu nhiên, nên Naive là mốc rất khó vượt. Vì vậy mọi kết quả trong đề tài đều được so với
Naive trước tiên. Mô hình không dự báo trực tiếp mức giá mà dự báo **log-return** (giá tăng/giảm bao nhiêu phần trăm),
rồi đổi lại ra giá: dự báo mức giá trực tiếp làm sai số trông nhỏ một cách giả tạo.

### 2. Câu hỏi nghiên cứu và thí nghiệm tương ứng

Mỗi câu hỏi được trả lời bằng một (hoặc vài) **bước** thí nghiệm. Mỗi bước là một file trong `configs/`, kết quả nằm
trong `results/<tên bước>/` và `reports/ket_qua/<tên bước>/`.

| Câu hỏi | Hỏi bằng lời thường | Thí nghiệm: so sánh cái gì với cái gì | Bước (`configs/`) | Trả lời |
|---|---|---|---|---|
| **CH1 – Mô hình** | Mô hình phức tạp hơn (BiLSTM) có dự báo tốt hơn mô hình đơn giản hơn không? | Cùng dữ liệu giá, so 6 mô hình: Naive, ARIMA, RNN, LSTM, LSTM có cùng số tham số với BiLSTM, BiLSTM. Thêm LightGBM, Random Forest (học máy) trên cùng đặc trưng | `1_so_sanh_mo_hinh`, `1b_hoc_may_ohlcv`, `3b_hoc_may_phai_sinh` | **Không.** BiLSTM không hơn LSTM, cũng không hơn LightGBM/RF |
| **CH2 – Chỉ báo kỹ thuật** | Thêm SMA, MACD, RSI, Ichimoku có giúp không? | BiLSTM bước 2 (giá + chỉ báo) so với bước 1 (chỉ giá) | `2_them_chi_bao_ky_thuat` | **Không.** Chỉ báo tính lại từ chính chuỗi giá nên không thêm thông tin mới |
| **CH3 – Phái sinh** | Thêm dữ liệu hợp đồng tương lai VN30F1M (basis, khối lượng, vị thế mở…) có giúp không? | BiLSTM bước 3 (+ phái sinh) so với bước 2 | `3_them_phai_sinh` | **Có.** Sai số giảm 3,4% so với bước 2, 4,1% so với Naive; giúp nhiều nhất ở nến ATC 14:45 |
| **CH4 – Tin tức** | Thêm điểm tình cảm tin tức tài chính có giúp thêm không? | BiLSTM bước 4 (+ tin tức) so với bước 3 | `4_them_tin_tuc` | **Không** giúp thêm khi đã có phái sinh |
| **CH5 – Giao dịch** | Dự báo đó có biến thành lãi thật sau phí, trượt giá, thuế không? | Chiến lược BUY/SELL/HOLD trên VN30F1M, chạy trên 6 tháng dữ liệu hoàn toàn mới (06–12/2026), so với EMA, mua-và-giữ, không giao dịch | `5_giao_dich_f1m`, `5b_giao_dich_f1m_lookback200` | **Chưa.** Lợi thế dự báo nhỏ hơn chi phí giao dịch: lỗ 0,76%, 2 lệnh |

### 3. Ý tưởng thiết kế: thêm từng thứ một (ablation study)

Để biết **thứ gì thực sự giúp**, mỗi bước chỉ thay đổi đúng một thứ so với bước trước, mọi thứ khác giữ nguyên (cùng
dữ liệu, cùng mô hình, cùng tham số, cùng cách chấm điểm). Nếu sai số giảm, phần giảm đó là nhờ thứ vừa thêm.

```mermaid
flowchart LR
    B1["Bước 1<br/>Giá OHLCV<br/>(so 6 mô hình)"] -->|"+ chỉ báo kỹ thuật"| B2["Bước 2"]
    B2 -->|"+ phái sinh VN30F1M"| B3["Bước 3"]
    B3 -->|"+ tin tức"| B4["Bước 4"]
    B3 -->|"đưa vào giao dịch"| B5["Bước 5 / 5b<br/>Tín hiệu VN30F1M<br/>trên Test mới"]
    B1 -.->|"cùng đặc trưng,<br/>đổi sang LightGBM/RF"| B1b["Bước 1b"]
    B3 -.->|"cùng đặc trưng,<br/>đổi sang LightGBM/RF"| B3b["Bước 3b"]
```

Bước 1b và 3b đi theo chiều ngược lại: **giữ nguyên dữ liệu, chỉ đổi mô hình**, để kiểm tra kết luận của CH3 có phụ
thuộc vào việc dùng BiLSTM hay không.

### 4. Làm sao biết "tốt hơn" là thật, không phải may mắn

| Thuật ngữ | Nghĩa đơn giản |
|---|---|
| Train / Validation / Test | Chia dữ liệu theo thời gian: học trên quá khứ (Train 2023–06/2025), chọn tham số trên đoạn sau (Validation 07–12/2025), chấm điểm cuối cùng trên đoạn chưa từng thấy (Test 01–05/2026). Không xáo trộn, để mô hình không "nhìn trộm tương lai" |
| MAE | Sai số tuyệt đối trung bình, tính bằng điểm chỉ số VN30. Càng nhỏ càng tốt |
| DA | Tỷ lệ đoán đúng hướng tăng/giảm |
| Diebold–Mariano (DM) | Kiểm định thống kê: chênh lệch sai số giữa hai mô hình có thật không hay chỉ do ngẫu nhiên. p < 0,05 nghĩa là có ý nghĩa |
| Walk-forward | Chia lại thành 4 giai đoạn (mỗi quý một lần), huấn luyện lại và chấm điểm từng giai đoạn, xem mô hình có thắng ổn định không |
| Seed | Mạng nơ-ron cho kết quả hơi khác nhau mỗi lần chạy; chạy 5 lần (5 seed) và báo cáo trung bình ± độ lệch chuẩn |
| Khóa Test (`TEST_LOCK.json`) | Tập Test của mỗi bước chỉ được chấm một lần; đổi thiết kế rồi chạy lại thì script tự dừng. Tránh việc thử đi thử lại đến khi ra số đẹp |

**Quy tắc kết luận (chốt trước khi chạy Test).** A chỉ được gọi là tốt hơn B khi đạt **cả ba**: (1) MAE trên Test thấp
hơn; (2) DM p < 0,05; (3) thắng ở đa số trong 4 giai đoạn walk-forward. Thiếu một điều kiện thì kết luận "không khác
biệt có ý nghĩa".

### 5. Kết quả chính trong một đoạn

Ở khung 5 phút, **dữ liệu thị trường phái sinh là nguồn thông tin duy nhất giúp dự báo VN30 tốt hơn rõ rệt**: sai số
giảm khoảng 4% so với Naive và đoán đúng hướng khoảng 61%, ổn định ở mọi giai đoạn và với mọi loại mô hình (BiLSTM,
LightGBM, Random Forest). Mô hình phức tạp hơn, chỉ báo kỹ thuật và tin tức đều không giúp thêm. Tuy nhiên lợi thế
này còn nhỏ hơn chi phí giao dịch, nên chiến lược trên VN30F1M chưa có lãi. Bảng đầy đủ:
[`reports/ket_qua/tong_hop_ablation.md`](reports/ket_qua/tong_hop_ablation.md).

---

## Hệ thống 5 môđun (chi tiết kỹ thuật)

Hệ thống gồm 5 môđun nối tiếp nhau, đúng theo Chương 2 của Thuyết minh: dữ liệu VN30, VN30F1M và tin tức đi qua môđun
tiền xử lý và môđun tình cảm, thành đặc trưng cho môđun dự báo; dự báo được môđun giao dịch chuyển thành tín hiệu
BUY/HOLD/SELL trên VN30F1M, rồi đóng gói cho Web Demo.

```mermaid
flowchart LR
    A["2.2 Thu thập và<br/>tiền xử lý dữ liệu"] --> C["2.4 Dự báo<br/>chỉ số VN30"]
    B["2.3 Phân tích<br/>tình cảm tin tức"] --> C
    A --> B
    C --> D["2.5 Tín hiệu<br/>giao dịch VN30F1M"]
    D --> E["2.6 Web Demo"]
```

| Môđun (Thuyết minh) | Thư mục code | Đầu vào → đầu ra | Trạng thái |
|---|---|---|---|
| 2.2 Thu thập và tiền xử lý dữ liệu | `src/vn30/m2_2_du_lieu/`, `scripts/m2_2_du_lieu/` | Nến 5 phút VN30, VN30F1M → đặc trưng giá, kỹ thuật, phái sinh | Xong |
| 2.3 Phân tích tình cảm tin tức | `src/vn30/m2_3_tinh_cam/` | Tin CafeF → 6 cột tình cảm theo nến 5 phút | Xong phần đặc trưng; đang bổ sung code chấm điểm FiNTA |
| 2.4 Dự báo chỉ số VN30 | `src/vn30/m2_4_du_bao/` | Đặc trưng → dự báo giá đóng cửa nến kế tiếp | Xong |
| 2.5 Chuyển dự báo thành tín hiệu giao dịch | `src/vn30/m2_5_giao_dich/` | Dự báo → BUY/HOLD/SELL, backtest, gói mô hình | Xong; đang bổ sung Stop-loss/Take-profit |
| 2.6 Web Demo | `src/vn30/m2_6_web_demo/`, `web_demo/` | Gói mô hình → giao diện dự báo, tín hiệu, backtest | Có bản đầu tiên (Streamlit, 5 trang); xem `web_demo/README.md` |

---

## Môđun 2.2 – Thu thập và tiền xử lý dữ liệu

| Bước | Việc | Code |
|---|---|---|
| 2.2.1 Thu thập | VN30 và VN30F1M nến 5 phút 03/01/2023–29/05/2026; tải thêm 01/06–04/12/2026 từ API biểu đồ DNSE và nối vào (đoạn trùng khớp 100%) | `m2_2_du_lieu/dnse.py`, `scripts/m2_2_du_lieu/fetch_dnse_5m.py`, `build_extended_data.py` |
| 2.2.4 Dữ liệu live (Web Demo) | Nến mới sau 04/12/2026 nối vào `data/live/`, không sửa `data/processed/` (Test bước 5 đã khóa theo dữ liệu đó) | `m2_2_du_lieu/live.py`, `scripts/m2_2_du_lieu/update_live_data.py` |
| 2.2.2 Làm sạch, chia tập, cửa sổ trượt | Chia Train/Validation/Test theo ngày; cửa sổ không vượt qua ngày (trừ biến thể 5b); chuẩn hóa chỉ fit trên Train | `m2_2_du_lieu/data.py` |
| 2.2.3 Đặc trưng | OHLCV + ngữ cảnh phiên; chỉ báo kỹ thuật (SMA, MACD, RSI, Ichimoku); phái sinh (basis, lợi suất F1M, khối lượng, OI, ngày đáo hạn) | `m2_2_du_lieu/features/` |

Dữ liệu: `data/raw/` (gốc, không sửa tay) và `data/processed/` (tạo bằng script), xem README trong từng thư mục.

## Môđun 2.3 – Phân tích tình cảm tin tức

| Bước | Việc | Code |
|---|---|---|
| 2.3.1 Thu thập tin | 27.345 bài CafeF (08/2018–05/2026) | `data/raw/cafef_financial_news.csv` |
| 2.3.2 Chấm điểm | FiNTA (PhoBERT-base-v2 fine-tune): P(Bullish), P(Bearish), P(Uncertainty); điểm = P(Bullish) − P(Bearish) | đang bổ sung |
| 2.3.3 Gộp theo nến | 6 cột Macro/Stock: trong phiên, phiên trước, số tin; chỉ dùng tin đã đăng trước khi nến đóng | `m2_3_tinh_cam/sentiment.py` |

## Môđun 2.4 – Dự báo chỉ số VN30

Môđun này gồm 4 bước của **ablation study**: bước 1 so sánh lần lượt từng mô hình, bước 2–4 thêm lần lượt từng nhóm
đặc trưng. Mỗi bước là một file cấu hình trong `configs/` (tên file = tên thư mục kết quả).

| Bước | Cấu hình | Việc | Kết luận (quy tắc chốt trước khi chạy Test) |
|---|---|---|---|
| 1 | `1_so_sanh_mo_hinh` | Naive, ARIMA, RNN, LSTM, LSTM tương đương tham số, BiLSTM trên giá OHLCV + ngữ cảnh phiên | BiLSTM không khác LSTM có ý nghĩa; chưa tốt hơn Naive có ý nghĩa (trong các mô hình, chỉ RNN tốt hơn Naive có ý nghĩa) |
| 2 | `2_them_chi_bao_ky_thuat` | Bước 1 + chỉ báo kỹ thuật | Không cải thiện: sai số tăng nhẹ (+0,27%), không có ý nghĩa, thua 4/4 cửa sổ walk-forward |
| 3 | `3_them_phai_sinh` | Bước 2 + phái sinh VN30F1M | **Có đóng góp** (đạt cả 3 điều kiện, MAE −3,4%); tốt hơn Naive có ý nghĩa |
| 4 | `4_them_tin_tuc` | Bước 3 + tình cảm tin tức | Không khác biệt có ý nghĩa so với bước 3 |

**Baseline học máy (bước 1b, 3b).** Hai bước này nằm ngoài chuỗi ablation, dùng để trả lời câu hỏi: mô hình cây có
dự báo tốt hơn mạng hồi quy khi dùng cùng đặc trưng không? LightGBM (loss Huber, dừng sớm theo Validation) và Random
Forest dự báo cùng biến mục tiêu (log-return nến kế tiếp), dùng cùng cửa sổ L nến (trải phẳng), cùng cách chia tập,
cùng chuẩn hóa, cùng seed, cùng walk-forward và cùng quy tắc 3 điều kiện. Tham số chọn trên Validation (lookback
12/24/36 × 4 cấu hình riêng của mỗi mô hình); bước 3b dùng lại tham số đã khóa ở bước 1b.

| Bước | Cấu hình | Đặc trưng | MAE Test (Naive 2,2881) | So với Naive | So với BiLSTM cùng đặc trưng |
|---|---|---|---|---|---|
| 1b | `1b_hoc_may_ohlcv` | như bước 1 | BiLSTM 2,2648 · LightGBM 2,2474 · RF 2,2471 | Cả hai tốt hơn có ý nghĩa (−1,8%; 4/4 cửa sổ) | Không khác biệt có ý nghĩa (DM p 0,052 / 0,050; thắng 2/4 / 1/4 cửa sổ) |
| 3b | `3b_hoc_may_phai_sinh` | như bước 3 | BiLSTM 2,1935 · LightGBM 2,1766 · RF 2,1887 | Cả hai tốt hơn có ý nghĩa (−4,9% / −4,4%; 4/4 cửa sổ) | Không khác biệt có ý nghĩa (DM p 0,078 / 0,71; thắng 2/4 cửa sổ) |

Kết luận: với cùng đặc trưng, mô hình cây và BiLSTM cho sai số ngang nhau; với mọi mô hình, thêm dữ liệu phái sinh
đều làm sai số giảm rõ. Vậy **dữ liệu phái sinh, không phải kiến trúc mô hình, là yếu tố quyết định**.

**So sánh công bằng.** Mọi bước dùng chung giao thức khai báo một lần trong `configs/base.yaml`:

| Tiêu chí chung | Giá trị |
|---|---|
| Chia dữ liệu | Train 03/01/2023–30/06/2025 · Validation 07–12/2025 · Test 01/01–29/05/2026 (cùng tập nến cho mọi mô hình) |
| Tham số | Bước 1 chọn trên Validation bằng cùng một lưới cho mọi mô hình; bước 2–4 dùng đúng tham số BiLSTM đã khóa ở bước 1 |
| Khung train | Huber loss, Adam, dừng sớm theo Validation, giảm learning rate, clip gradient |
| Computational budget | **Full**: lưới 24 cấu hình (lookback 12/24/36 × hidden 32/64 × dropout 0,1/0,2 × lr 0,001/0,0005), tối đa 60 epoch, 6 bậc ARIMA |
| Seed | 2 seed khi chọn tham số; 5 seed khi chạy cuối, báo cáo trung bình ± độ lệch chuẩn |
| Độ bền | 4 cửa sổ walk-forward × 3 seed |
| Kết luận | Đạt cả 3: MAE Test thấp hơn · Diebold–Mariano p < 0,05 · thắng đa số cửa sổ walk-forward |

**Kiểm tra độ vững theo computational budget.** Chuỗi 1 → 4 đã chạy ở hai mức: reduced (lưới 4 cấu hình, tối đa
30 epoch, 3 seed) và full (bảng trên). Kết luận chính giữ nguyên ở cả hai mức: phái sinh VN30F1M là nhóm duy nhất có
đóng góp, tin tức không giúp thêm, BiLSTM không hơn LSTM. Hai kết luận phụ nằm sát ngưỡng p = 0,05 thì đổi: ở mức
reduced, LSTM tốt hơn Naive có ý nghĩa và chỉ báo kỹ thuật làm sai số tăng có ý nghĩa; ở mức full thì cả hai đều không
còn ý nghĩa. Ở mức full, LSTM và BiLSTM dừng sớm trước epoch 60 (đã hội tụ); RNN học chậm hơn, một số lần
train đạt tốt nhất gần epoch 60 nên có thể còn cải thiện nhẹ. Hai mức tách riêng: kết quả chính thức (full) ở
[`results/`](results/README.md). Kết quả reduced không đưa vào bản nộp, chỉ giữ bảng tổng hợp
`reports/ket_qua/tong_hop_ablation_reduced.md`. Mức reduced khai báo trong `configs/budget/reduced.yaml` và chạy lại
được bằng `--budget reduced`.

Mỗi bước chỉ khác ở `features` (thêm đúng một nhóm) và `models`. Pipeline tự dừng nếu bước làm mốc (`compare_with`)
hoặc bước cung cấp tham số (`hyperparams_from`) chạy với giao thức khác; `tests/` kiểm tra chuỗi cấu hình luôn đúng
quy tắc này. Thêm một bước: tạo `configs/<số>_them_<nhóm>.yaml` với `features` = bước trước + nhóm mới,
`compare_with` = bước trước, `hyperparams_from: 1_so_sanh_mo_hinh`.

Code: `m2_4_du_bao/` (`models`, `train`, `arima`, `tree_models`, `pipeline`, `metrics`, `stats_tests`, `report`).
Kết quả: `reports/ket_qua/tong_hop_ablation.md` và `reports/ket_qua/<bước>/`.

## Môđun 2.5 – Chuyển dự báo thành tín hiệu giao dịch

Một bước (`configs/5_giao_dich_f1m.yaml`), đánh giá trên **Test mới 01/06–04/12/2026** chưa dùng ở vòng nào trước:

| Bước con | Việc | Đoạn dữ liệu dùng |
|---|---|---|
| 2.5.a Chọn đặc trưng | Random Forest + block permutation importance, chỉ trên Train | Train |
| 2.5.b Mô hình | BiLSTM, tham số khóa từ bước 1 của môđun 2.4, 5 seed; chọn bản đầy đủ hay bản đã lọc đặc trưng | Val-ES 07–12/2025 |
| 2.5.c Calibration | Đổi lợi suất VN30 dự báo sang lợi suất VN30F1M | Val-Calibration 01–02/2026 |
| 2.5.d Tín hiệu | BUY/SELL khi lợi suất dự báo vượt chi phí khứ hồi + ngưỡng z; HOLD giữ vị thế; không giữ qua đêm | Chọn z trên Val-Strategy 03–05/2026 |
| 2.5.e Backtest | Phí HNX/VSDC/môi giới, trượt giá 1 tick mỗi chiều, thuế; so với EMA9/21, Buy&Hold trong ngày, NoTrade; kiểm định hoán vị | Test 06–12/2026 |
| 2.5.f Đóng gói | Trọng số 5 seed, chuẩn hóa, danh sách đặc trưng, calibration, z → `models/m2_5_bilstm_vn30_5m/` | — |

Kết quả: dự báo VN30 **tốt hơn Naive có ý nghĩa** (MAE 1,5969 so với 1,6430, tức −2,8%; Diebold–Mariano p < 0,0001;
5/5 seed); chiến lược **chưa có lãi** sau phí + trượt giá + thuế: −759.511đ (−0,76%) với 2 lệnh trên Test, vì lợi suất dự
báo hiếm khi vượt chi phí khứ hồi (công thức thuế đang chờ xác nhận). Chi tiết: `reports/ket_qua/5_giao_dich_f1m/`.

**Bước 5b – lookback 200** (`configs/5b_giao_dich_f1m_lookback200.yaml`): như bước 5, chỉ đổi hai điểm: cửa sổ 200 nến
và cửa sổ được lấy qua các phiên trước (`cross_day_window: true`). Mọi thứ khác giữ nguyên để so được với bước 5. Gói
mô hình lưu riêng ở `models/m2_5_bilstm_vn30_5m_lookback200/`, không ghi đè gói của bước 5.

Code: `m2_5_giao_dich/` (`strategy`, `trading_pipeline`, `bundle`), `m2_4_du_bao/feature_selection.py`.

## Bộ mô hình dự báo đa khung thống nhất & Môđun 2.6 – Web Demo

- **Bộ mô hình đa khung (`models/forecast/`):** ba chân trời dự báo chạy trên **một engine duy nhất**
  (`vn30_forecast_engine.py`, hoàn toàn `price_only` dùng giá VN30 + phái sinh VN30F1M):
  - `5m` (**5 phút**, $h=1$): **BiLSTM** (28 đặc trưng, lookback 96 — VN30 Spot đúng hướng 59,48%, MAE 1,5326)
  - `30m` (**30 phút**, $h=6$): **PatchTST** (12 đặc trưng, lookback 12 — VN30 Spot đúng hướng 56,01%, MAE 3,8977; đạt Cổng 1)
  - `60m` (**60 phút**, $h=12$): **TiDE** (12 đặc trưng, lookback 12 — VN30 Spot đúng hướng 55,41%, MAE 5,3537; đạt Cổng 1)
- **Tín hiệu & Backtest (Module 6, `src/vn30/m2_6_trading/`):** nối trực tiếp với đầu ra `5m BiLSTM`
  (`data/module6/5m_BiLSTM_signals.csv`), thêm xác nhận ≥ 3/4 chỉ báo (RSI, MACD, SMA20/50, Ichimoku) và SL/TP theo ATR:
  bản chốt v1.1.0 đạt **+3,37% (+3.374.292 đ)**, 12 lệnh, win rate 58,33%, Sharpe 1,83, MaxDD −1,48% (03/09–04/12/2026).
- **Web Demo (`web_demo/streamlit_app.py`, `src/vn30/m2_6_web_demo/`):** giao diện Streamlit 11 trang
  (`https://vn30forecast-ai-ftu.streamlit.app`), xem [web_demo/README.md](web_demo/README.md).

---

## Cài đặt và chạy (Windows, PowerShell, đứng ở thư mục gốc repo)

```powershell
powershell -ExecutionPolicy Bypass -File .\setup.ps1          # tạo .venv, cài phụ thuộc, chạy test

# Chạy Web Demo cục bộ
.venv\Scripts\streamlit.exe run web_demo\streamlit_app.py

# Môđun 2.2: cập nhật dữ liệu live cho Web Demo (sau 14:50 mỗi ngày giao dịch; ghi vào data/live/)
.venv\Scripts\python.exe scripts\m2_2_du_lieu\update_live_data.py

# Môđun 2.4: chuỗi ablation bước 1 → 4 + bảng tổng hợp
.venv\Scripts\python.exe scripts\run_ablation.py
.venv\Scripts\python.exe scripts\run_experiment.py --config configs\1b_hoc_may_ohlcv.yaml
.venv\Scripts\python.exe scripts\run_experiment.py --config configs\3b_hoc_may_phai_sinh.yaml
.venv\Scripts\python.exe scripts\run_ablation.py --chi-tong-hop

# Môđun 2.5: tín hiệu giao dịch + backtest + gói mô hình bước 5
.venv\Scripts\python.exe scripts\run_experiment.py --config configs\5_giao_dich_f1m.yaml
```

Bước đã chạy xong được bỏ qua (chỉ lập lại bảng); lần chạy bị ngắt thì chạy lại đúng lệnh cũ để chạy tiếp phần còn
thiếu (**không** thêm `--force-rerun-test`: cờ này xóa dự báo Test đã có). Sau mỗi lần chạy thật, bảng kết quả tự chép
vào `reports/ket_qua/`, gói mô hình vào `models/`.

**Thời gian chạy (full computational budget, GPU laptop):** chuỗi 1 → 4 khoảng 7 giờ (bước 1 chiếm khoảng 5 giờ), bước 1b
khoảng 30 phút, bước 3b khoảng 1,5 giờ (Random Forest chạy trên CPU), bước 5 khoảng 30 phút, bước 5b khoảng 1–1,5 giờ. Script giữ Windows không tự ngủ khi máy rảnh, nhưng không chặn được việc gập
máy hay chuyển sang pin: khi chạy dài, cắm sạc và đặt *Power Options → Choose what closing the lid does → Plugged in:
Do nothing*.

## Cấu trúc thư mục

```
├── configs/                 base.yaml (giao thức chung) + cấu hình các bước thực nghiệm
├── data/                    raw/ (dữ liệu gốc), processed/, live/ (Web Demo), module6/ (tín hiệu 5m/30m/60m)
├── docs/                    tài liệu hướng dẫn sử dụng web (PDF + LaTeX) và đặc tả module 6
├── models/
│   ├── forecast/            bộ 3 mô hình đa khung chốt (5m BiLSTM, 30m PatchTST, 60m TiDE) + vn30_forecast_engine.py
│   └── m2_5_bilstm_vn30_5m/ gói 5-seed BiLSTM của bước 5 bài báo
├── notebooks/               xem kết quả, xem kiến trúc mô hình (không chứa logic)
├── reports/                 ket_qua/ (bảng kết quả từng bước + tổng hợp ablation), figures/ (hình cho bài báo)
├── results/                 đầu ra lần chạy chính thức (full) + TEST_LOCK; danh mục trong results/README.md
├── scripts/
│   ├── m2_2_du_lieu/        tải nến DNSE, nối dữ liệu, xuất ma trận đặc trưng
│   ├── m2_4_du_bao/         phân tích bổ sung (trùng lặp chỉ báo kỹ thuật)
│   ├── run_ablation.py      môđun 2.4: chạy bước 1 → 4 theo thứ tự + bảng tổng hợp
│   ├── run_experiment.py    chạy một bước theo file cấu hình
│   ├── web_check.py         kiểm thử nhanh 11 trang Web Demo + số liệu chốt
│   └── bao_cao/             cập nhật notebook kết quả, gom số liệu + vẽ hình cho bài báo
├── src/vn30/
│   ├── config.py, utils.py  đọc cấu hình, giao thức so sánh, tiện ích chung
│   ├── m2_2_du_lieu/        môđun 2.2
│   ├── m2_3_tinh_cam/       môđun 2.3
│   ├── m2_4_du_bao/         môđun 2.4
│   ├── m2_5_giao_dich/      môđun 2.5
│   ├── m2_6_trading/        động cơ tín hiệu & backtest module 6 (xác nhận 4 chỉ báo + SL/TP)
│   └── m2_6_web_demo/       môđun 2.6 (Web Demo Streamlit + forecast_models.py)
├── web_demo/                entry point Streamlit (streamlit_app.py) & requirements.txt
└── tests/                   chống rò rỉ dữ liệu, giao thức ablation, thời điểm khớp lệnh, Web Demo
```

## Đối chiếu với bộ hồ sơ nghiệm thu trên Google Drive

Bộ hồ sơ nộp trên Drive chia thành 8 thư mục [1]–[8]. Bảng dưới cho biết mỗi thư mục ứng với phần nào trong repo.

| Drive | Trong repo | Ghi chú |
|---|---|---|
| [1] Báo cáo tổng hợp kết quả nghiên cứu | — | Chỉ có trên Drive |
| [2] Bài viết NCKH | — | Chỉ có trên Drive |
| [3] Bộ dữ liệu nghiên cứu | `data/`, `src/vn30/m2_2_du_lieu/`, `scripts/m2_2_du_lieu/` | Môđun 2.2 |
| [4] Module financial sentiment analysis | `src/vn30/m2_3_tinh_cam/`, `notebooks/cafef_finta_sentiment.ipynb` | Môđun 2.3; dữ liệu tin tức đầy đủ chỉ có trên Drive |
| [5] Module dự báo chỉ số VN30 | `models/forecast/`, `src/vn30/m2_4_du_bao/` | Bộ 3 mô hình 5m/30m/60m |
| [6] Module Trading signal support & Backtesting | `src/vn30/m2_6_trading/`, `data/module6/`, `docs/module6/` | Web Demo tính lại backtest khi chạy; bảng kết quả xuất sẵn nằm trên Drive [6] |
| [7] Thực nghiệm và đánh giá (VN30) | `configs/`, `results/`, `src/vn30/m2_5_giao_dich/`, `scripts/run_ablation.py`, `scripts/run_experiment.py`, `reports/` | Bước 1–5b |
| [8] Web demo - VN30Forecast AI | `web_demo/`, `src/vn30/m2_6_web_demo/`, `docs/huong_dan/`, `.streamlit/` | Hướng dẫn sử dụng và báo cáo kỹ thuật web demo ở `docs/huong_dan/` |

Lưu ý: trong repo, tiền tố `m2_6_` dùng cho cả động cơ Module 6 (`m2_6_trading`) và Web Demo (`m2_6_web_demo`).
Tên package giữ nguyên để không làm hỏng bản Web Demo đang chạy.

## Nguyên tắc

1. **Code viết một lần, mỗi bước chỉ khác file cấu hình.**
2. **Dữ liệu gốc không sửa tay**; mọi xử lý là script.
3. **Kết quả không ghi đè**: mỗi thiết kế một thư mục `results/<bước>/run_<dấu vân tay>/`.
4. **Test chỉ chạy một lần**: `results/<bước>/TEST_LOCK.json`; đổi thiết kế rồi chạy lại thì script dừng
   (trừ `--force-rerun-test`, phải ghi rõ trong báo cáo).
5. **Mọi lựa chọn làm trên Train/Validation**; môđun 2.5 ghi lựa chọn vào `lua_chon_truoc_test.json` trước khi chấm Test.
