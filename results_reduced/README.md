# results_reduced – kết quả mức reduced computational budget (kiểm tra độ vững)

Lần chạy đầu (30/10–05/12/2026) với lưới và khung train nhỏ hơn. **Không phải kết quả chính thức** (kết quả chính thức,
mức full: `results/`, danh mục ở `results/README.md`). Giữ lại để chứng minh kết luận chính không phụ thuộc
computational budget (báo cáo mục 3.4).

| Bước | Kết quả reduced |
|---|---|
| 1 – So sánh mô hình | `1_so_sanh_mo_hinh/run_c07ea65f26` |
| 2 – + Chỉ báo kỹ thuật | `2_them_chi_bao_ky_thuat/run_75c6c91e40` |
| 3 – + Phái sinh | `3_them_phai_sinh/run_b653ce4800` |
| 4 – + Tin tức | `4_them_tin_tuc/run_095111c093` |
| 5 – Tín hiệu giao dịch | `5_giao_dich_f1m/run_085515f516` |

Bảng tổng hợp: `reports/ket_qua/tong_hop_ablation_reduced.md`.

**Khác full ở đâu** (`configs/budget/reduced.yaml`): lưới 4 cấu hình (full 24), tối đa 30 epoch (full 60),
patience 5 (full 8), lr_patience 2 (full 3), 4 bậc ARIMA (full 6), seed chọn tham số 1 (full 2), seed cuối 3 (full 5; bước 5 giữ seed riêng),
seed walk-forward 2 (full 3). Dữ liệu, cách chia tập, đặc trưng, mô hình, walk-forward và quy tắc kết luận giống hệt.

**Tái lập bằng code hiện tại** (dấu vân tay thiết kế khớp đúng các thư mục trên, nên lệnh chỉ lập lại bảng, không chạy
lại Test):

```powershell
.venv\Scripts\python.exe scripts\run_ablation.py --budget reduced
.venv\Scripts\python.exe scripts\run_experiment.py --config configs\5_giao_dich_f1m.yaml --budget reduced
```

Kết quả reduced chỉ ghi vào `results_reduced/`; không đụng `results/`, `reports/ket_qua/<bước>/`, `models/`.

**So với full:** kết luận chính giữ nguyên (phái sinh có đóng góp; tin tức không giúp thêm; BiLSTM không hơn LSTM;
chiến lược bước 5 lỗ −759.511đ, 2 lệnh ở cả hai mức). Hai kết luận phụ sát ngưỡng p = 0,05 đổi: chỉ báo kỹ thuật làm sai
số tăng có ý nghĩa (reduced p = 0,030; full p = 0,27) và LSTM tốt hơn Naive (reduced p = 0,023; full p = 0,070).
