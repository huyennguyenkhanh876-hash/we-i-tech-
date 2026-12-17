# scripts – lệnh chạy

Mọi lệnh chạy từ thư mục gốc repo (`.venv\Scripts\python.exe scripts\...` trên Windows). Script chỉ là điểm chạy;
logic nằm trong `src/vn30/`.

| Script | Môđun | Việc |
|---|---|---|
| `m2_2_du_lieu/fetch_dnse_5m.py` | [3] Dữ liệu | Tải nến 5 phút VN30 và VN30F1M từ API công khai DNSE vào `data/raw/` |
| `m2_2_du_lieu/fetch_dnse_5m_history.py` | [3] Dữ liệu | Tải toàn bộ lịch sử DNSE còn giữ (VN30 từ 2020, VN30F1M từ 2018) + báo cáo kiểm tra |
| `m2_2_du_lieu/build_extended_data.py` | [3] Dữ liệu | Nối file Phase2 với dữ liệu DNSE thành `data/processed/*_ext.csv` |
| `m2_2_du_lieu/update_live_data.py` | [3] Dữ liệu | Nối nến mới vào `data/live/` cho Web Demo (sau 14:50 mỗi ngày giao dịch) |
| `m2_2_du_lieu/export_features.py` | [3] Dữ liệu | Xuất ma trận đặc trưng của từng bước để mô tả, kiểm tra |
| `run_experiment.py` | [7] Thực nghiệm | Chạy một bước theo file cấu hình: `--config configs/<bước>.yaml` |
| `run_ablation.py` | [7] Thực nghiệm | Chạy chuỗi bước 1 → 4 theo thứ tự và lập bảng tổng hợp (`--chi-tong-hop`: chỉ lập bảng) |
| `m2_4_du_bao/kiem_tra_trung_lap_chi_bao_ky_thuat.py` | [7] Thực nghiệm | Phân tích bổ sung bước 2 trên Validation: chỉ báo trùng lặp có làm mô hình kém đi không |
| `bao_cao/paper_collect.py` | Báo cáo | Gom số liệu từ các lần chạy chính thức và vẽ hình cho bài báo (`reports/figures/`) |
| `bao_cao/update_results_notebook.py` | Báo cáo | Chạy lại `notebooks/ket_qua.ipynb` và lưu kết quả vào chính file đó |
| `web_check.py` | [8] Web Demo | Kiểm thử nhanh 11 trang Web Demo bằng Streamlit AppTest (không cần trình duyệt) |

Các lần chạy thật bỏ qua bước đã có kết quả; chạy bị ngắt thì chạy lại đúng lệnh cũ. **Không** thêm
`--force-rerun-test` (cờ này xóa dự báo Test đã khóa).
