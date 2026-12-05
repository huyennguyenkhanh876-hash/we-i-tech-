# notebooks

Chỉ dùng để **xem kết quả và khám phá**, không chứa logic thí nghiệm (mọi cách tính nằm trong `src/vn30/` và `configs/`).

- `ket_qua.ipynb`: tổng hợp bước 1–4 (bảng, Diebold–Mariano, walk-forward, biểu đồ); tự chạy lại sau mỗi lần chạy thật.
- `xem_kien_truc_mo_hinh.ipynb`: dựng và in kiến trúc các mô hình, không train.

Dùng code của repo trong notebook:

```python
import sys; sys.path.insert(0, "../src")
from vn30.m2_2_du_lieu.data import load_prices
df = load_prices("../data/raw/VN30_Spot_5m_Phase2_2023_2026.csv")
```
