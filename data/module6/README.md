# data/module6 – dữ liệu đầu vào của module [6]

Engine tín hiệu và backtest (`src/vn30/m2_6_trading/`) đọc các tệp ở đây; đường dẫn khai báo trong
`src/vn30/m2_6_trading/config.py` (đổi được bằng biến môi trường `VN30_SPOT_CSV`, `VN30_FUT_CSV`, `VN30_AI_SIGNAL_CSV`).

| Tệp | Nội dung |
|---|---|
| `5m_BiLSTM_signals.csv` | Dự báo và tín hiệu thô của mô hình 5 phút (`models/forecast/5m/`), mỗi nến một dòng |
| `30m_PatchTST_signals.csv`, `60m_TiDE_signals.csv` | Như trên cho khung 30 và 60 phút; lưu để tham chiếu, engine hiện chỉ giao dịch theo khung 5 phút |
| `VN30_5m_DNSE_2020-05-11_2026-12-05.csv` | VN30 spot 5 phút để tính chỉ báo; bản sao y hệt `data/raw/` (giữ ở đây để engine tự đủ dữ liệu) |
| `VN30F1M_5m_2018-08-13_2026-12-05_cleaned.csv` | VN30F1M 5 phút đã làm sạch (có High/Low) để khớp lệnh và kiểm tra SL/TP |
| `forecast_module_replication.json` | Kết quả chạy lại đúng luật của mô hình 5 phút: trùng khớp hoàn toàn (xem `docs/module6/ALGORITHM.md`) |
