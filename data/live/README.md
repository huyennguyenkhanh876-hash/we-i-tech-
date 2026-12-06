# data/live – dữ liệu cập nhật cho Web Demo

| File | Nội dung |
|---|---|
| `VN30_Spot_5m_live.csv` | Toàn bộ `data/processed/VN30_Spot_5m_2023_2026_ext.csv` + nến VN30 mới sau 04/12/2026 14:45 |
| `VN30F1M_5m_live.csv` | Toàn bộ `data/processed/VN30F1M_5m_2023_2026_ext.csv` + nến VN30F1M mới (OpenInterest để trống, như phần DNSE) |
| `cap_nhat.json` | Lần cập nhật gần nhất: thời điểm, nến cuối, số nến trùng khớp, số nến mới |

Cập nhật (sau 14:50 mỗi ngày giao dịch; chạy giữa phiên cũng được, nến đang chạy dở bị bỏ qua):

```powershell
.venv\Scripts\python.exe scripts\m2_2_du_lieu\update_live_data.py
```

Mỗi lần chạy: tải lại 5 ngày gần nhất từ API công khai của DNSE, kiểm tra đoạn trùng khớp Close/Volume với dữ liệu đang
có (lệch thì dừng, không nối), rồi chỉ nối các nến sau nến cuối. Nến cũ không bao giờ bị ghi đè.

**Không sửa `data/processed/`.** Bước 5/5b đọc hai file `_ext.csv` ở đó, và dấu vân tay của Test đã khóa tính cả số dòng,
ngày cuối, tổng giá đóng cửa của chúng (`tests/test_live_data.py` kiểm tra điều này).

Web Demo đọc dữ liệu live bằng cấu hình bước 5 đã đổi đường dẫn:

```python
from vn30.config import load_config
from vn30.m2_2_du_lieu.live import live_config
cfg = live_config(load_config("configs/5_giao_dich_f1m.yaml"))   # data.prices / data.futures -> data/live/
```

Nến sau 04/12/2026 nằm **ngoài giai đoạn đánh giá**: dự báo trên đó chỉ để hiển thị, ghi rõ "dữ liệu mới, ngoài giai
đoạn kiểm định" trên web; độ tin cậy của mô hình vẫn là kết quả Test 01/06–04/12/2026.
