# configs – cấu hình các bước thực nghiệm (thực nghiệm [7])

Mỗi bước thực nghiệm là **một file YAML**; code dùng chung, chỉ cấu hình khác nhau. Tên file = tên thư mục kết quả
trong `results/` và `reports/ket_qua/`. Chạy: `python scripts/run_experiment.py --config configs/<file>.yaml`.

| File | Bước | Thay đổi so với bước làm mốc |
|---|---|---|
| `base.yaml` | — | Giao thức chung: chia dữ liệu, lưới tham số, seed, walk-forward, quy tắc kết luận |
| `1_so_sanh_mo_hinh.yaml` | 1 | Naive, ARIMA, RNN, LSTM, LSTM tương đương tham số, BiLSTM trên giá OHLCV |
| `1b_hoc_may_ohlcv.yaml` | 1b | Như bước 1, đổi sang LightGBM và Random Forest (mô hình cây) |
| `2_them_chi_bao_ky_thuat.yaml` | 2 | Bước 1 + chỉ báo kỹ thuật (SMA, MACD, RSI, Ichimoku) |
| `3_them_phai_sinh.yaml` | 3 | Bước 2 + dữ liệu phái sinh VN30F1M |
| `3b_hoc_may_phai_sinh.yaml` | 3b | Như bước 3, đổi sang LightGBM và Random Forest (mô hình cây) |
| `4_them_tin_tuc.yaml` | 4 | Bước 3 + tình cảm tin tức FiNTA (6 đầu vào) |
| `5_giao_dich_f1m.yaml` | 5 | Huấn luyện lại BiLSTM (24 đầu vào, cửa sổ 24 nến), tín hiệu giao dịch VN30F1M trên Test mới 01/06–04/12/2026 |
| `5b_giao_dich_f1m_lookback200.yaml` | 5b | Như bước 5, cửa sổ 200 nến (khoảng 4 phiên) được vượt qua ngày |
| `budget/reduced.yaml` | — | Mức tính toán giảm (lưới 4 cấu hình, 30 epoch, 3 seed) để kiểm tra độ vững: `--budget reduced` |

Bảng đối chiếu từng bước với câu hỏi nghiên cứu (CH1–CH5 = RQ1–RQ5) và số bảng trong bài báo nằm ở mục "Các bước
thực nghiệm" của `README.md` gốc.

**Quy tắc.** Một bước chỉ được đổi `features`, `models`, `label`, `description` so với `base.yaml`. Pipeline tự dừng
nếu bước làm mốc (`compare_with`) hoặc bước cung cấp tham số (`hyperparams_from`) chạy với giao thức khác
(`src/vn30/config.py`, `PROTOCOL_KEYS`); `tests/test_no_leakage.py` kiểm tra chuỗi cấu hình.

Thêm một bước: tạo `<số>_them_<nhóm>.yaml` với `features` = bước trước + nhóm mới, `compare_with` = bước trước,
`hyperparams_from: 1_so_sanh_mo_hinh`.
