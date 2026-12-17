# notebooks

| Notebook | Môđun | Nội dung |
|---|---|---|
| `cafef_finta_sentiment.ipynb` | [4] Tình cảm tin tức | Thu thập tin CafeF, chấm điểm FiNTA, gộp thành đặc trưng theo nến 5 phút (chạy trên Google Colab). Kết quả: `data/sentiment/` |
| `ket_qua.ipynb` | [7] Thực nghiệm | Tổng hợp bước 1–4: bảng, Diebold–Mariano, walk-forward, biểu đồ. Cập nhật bằng `scripts/bao_cao/update_results_notebook.py` |
| `xem_kien_truc_mo_hinh.ipynb` | [7] Thực nghiệm | Dựng và in kiến trúc các mô hình, minh họa cửa sổ đầu vào; không train |

Hai notebook kết quả chỉ để **xem**, không chứa logic thí nghiệm: mọi cách tính nằm trong `src/vn30/` và `configs/`.

Dùng code của repo trong notebook:

```python
import sys; sys.path.insert(0, "../src")
from vn30.m2_2_du_lieu.data import load_prices
df = load_prices("../data/raw/VN30_Spot_5m_Phase2_2023_2026.csv")
```
