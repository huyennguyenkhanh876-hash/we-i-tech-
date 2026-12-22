# Danh mục kết quả: mỗi bước một kết quả chính thức

Mỗi bước (một file trong `configs/`) cho ra **đúng một** kết quả chính thức: thư mục `run_<dấu vân tay>` mà
`TEST_LOCK.json` của bước đó trỏ tới. Tất cả chạy ở mức full computational budget.

Các lần chạy ở mức reduced (bước 1–5, kiểm tra độ vững) không đưa vào bản nộp; bảng tổng hợp của chúng ở
`reports/ket_qua/tong_hop_ablation_reduced.md`. Chạy lại bằng `--budget reduced` sẽ ghi vào `results_reduced/`.
`TEST_LOCK_history.jsonl` trong từng bước ghi lại lần khóa Test ở mức reduced để minh bạch.

| Bước | Trả lời câu hỏi | Kết quả chính thức | Bảng đã chép sang |
|---|---|---|---|
| 1 – So sánh mô hình | CH1 (RQ1) | `1_so_sanh_mo_hinh/run_5722782a70` | `reports/ket_qua/1_so_sanh_mo_hinh/` |
| 1b – Mô hình cây, đầu vào bước 1 | CH1 (RQ1) | `1b_hoc_may_ohlcv/run_fbf13d022c` | `reports/ket_qua/1b_hoc_may_ohlcv/` |
| 2 – + Chỉ báo kỹ thuật | CH2 (RQ2) | `2_them_chi_bao_ky_thuat/run_e4b6284127` | `reports/ket_qua/2_them_chi_bao_ky_thuat/` |
| 3 – + Phái sinh | CH2 (RQ2) | `3_them_phai_sinh/run_5da5894439` | `reports/ket_qua/3_them_phai_sinh/` |
| 3b – Mô hình cây, đầu vào bước 3 | CH2 (RQ2) | `3b_hoc_may_phai_sinh/run_d44d733f94` | `reports/ket_qua/3b_hoc_may_phai_sinh/` |
| 4 – + Tin tức | CH2 (RQ2) | `4_them_tin_tuc/run_e4878844ae` | `reports/ket_qua/4_them_tin_tuc/` |
| 5 – Giao dịch VN30F1M trên Test mới | CH3 (RQ3) | `5_giao_dich_f1m/run_a819f54161` → gói `models/m2_5_bilstm_vn30_5m/` (Web Demo dùng gói này) | `reports/ket_qua/5_giao_dich_f1m/` |
| 5b – Như bước 5, cửa sổ 200 nến | CH3 (RQ3) | `5b_giao_dich_f1m_lookback200/run_17aca794dc` (gói mô hình không đưa vào repo) | `reports/ket_qua/5b_giao_dich_f1m_lookback200/` |

CH1–CH5 là năm câu hỏi nghiên cứu, trùng với RQ1–RQ5 của bài báo (bảng ở mục 1 của `README.md` gốc). CH4 (bộ mô
hình đa khung) và CH5 (lớp tín hiệu) không phải một bước trong `configs/`: kết quả nằm ở `models/forecast/` và
`data/module6/`.

Bảng tổng hợp mọi bước: `reports/ket_qua/tong_hop_ablation.md`.

```
results/
└── <bước>/
    ├── TEST_LOCK.json            # khóa: Test của bước đã chạy với thiết kế nào (trỏ tới run chính thức)
    ├── TEST_LOCK_history.jsonl   # lần khóa trước (mức reduced)
    └── run_<dấu vân tay>/        # lần chạy thật: cấu hình, nhật ký, dự báo từng nến, bảng kết quả, kết luận
```

Cùng thiết kế thì cùng thư mục, nên chạy lại sau khi bị ngắt sẽ chạy tiếp, không làm lại từ đầu.
Chạy thử (`--quick`) tạo `quick_<dấu vân tay>/`, không dùng cho báo cáo.

Trong mỗi thư mục `run_*`: `BANG_KET_QUA.md` (bảng chính), `KET_LUAN.txt` (kết luận theo quy tắc 3 điều kiện),
`kiem_dinh_diebold_mariano.csv`, `walk_forward_tong_hop.csv`, dự báo từng nến và cấu hình đã dùng.
