# Danh mục kết quả: mỗi bước một kết quả chính thức

Mỗi bước (một file trong `configs/`) cho ra **đúng một** kết quả chính thức: thư mục `run_<dấu vân tay>` mà
`TEST_LOCK.json` của bước đó trỏ tới. Các thư mục `run_*` khác là lần chạy ở mức reduced computational budget, giữ lại
để kiểm tra độ vững (lịch sử khóa ghi trong `TEST_LOCK_history.jsonl`), **không** dùng cho báo cáo.

| Bước | Trả lời câu hỏi | Kết quả chính thức (full budget) | Lần chạy cũ (reduced, chỉ để đối chiếu) | Bảng đã chép sang |
|---|---|---|---|---|
| 1 – So sánh mô hình | CH1 | `1_so_sanh_mo_hinh/run_5722782a70` | `run_c07ea65f26` | `reports/ket_qua/1_so_sanh_mo_hinh/` |
| 1b – Học máy (giá) | CH1 | `1b_hoc_may_ohlcv/run_fbf13d022c` | — | `reports/ket_qua/1b_hoc_may_ohlcv/` |
| 2 – + Chỉ báo kỹ thuật | CH2 | `2_them_chi_bao_ky_thuat/run_e4b6284127` | `run_75c6c91e40` | `reports/ket_qua/2_them_chi_bao_ky_thuat/` |
| 3 – + Phái sinh | CH3 | `3_them_phai_sinh/run_5da5894439` | `run_b653ce4800` | `reports/ket_qua/3_them_phai_sinh/` |
| 3b – Học máy (+ phái sinh) | CH1, CH3 | `3b_hoc_may_phai_sinh/run_d44d733f94` | — | `reports/ket_qua/3b_hoc_may_phai_sinh/` |
| 4 – + Tin tức | CH4 | `4_them_tin_tuc/run_e4878844ae` | `run_095111c093` | `reports/ket_qua/4_them_tin_tuc/` |
| 5 – Tín hiệu giao dịch | CH5 | `5_giao_dich_f1m/run_a819f54161` → gói `models/m2_5_bilstm_vn30_5m/` (Web Demo dùng gói này) | `run_085515f516` | `reports/ket_qua/5_giao_dich_f1m/` |
| 5b – Lookback 200 | CH5 | `5b_giao_dich_f1m_lookback200/run_17aca794dc` → gói `models/m2_5_bilstm_vn30_5m_lookback200/` | — | `reports/ket_qua/5b_giao_dich_f1m_lookback200/` |

Bảng tổng hợp mọi bước: `reports/ket_qua/tong_hop_ablation.md`.

```
results/
└── <bước>/
    ├── TEST_LOCK.json            # khóa: Test của bước đã chạy với thiết kế nào (trỏ tới run chính thức)
    ├── TEST_LOCK_history.jsonl   # các lần khóa trước (mức reduced)
    └── run_<dấu vân tay>/        # lần chạy thật: cấu hình, nhật ký, dự báo từng nến, bảng kết quả, kết luận
```

Cùng thiết kế thì cùng thư mục, nên chạy lại sau khi bị ngắt sẽ chạy tiếp, không làm lại từ đầu.
Chạy thử (`--quick`) tạo `quick_<dấu vân tay>/`, không dùng cho báo cáo.

Trong mỗi thư mục `run_*`: `BANG_KET_QUA.md` (bảng chính), `KET_LUAN.txt` (kết luận theo quy tắc 3 điều kiện),
`kiem_dinh_diebold_mariano.csv`, `walk_forward_tong_hop.csv`, dự báo từng nến và cấu hình đã dùng.
