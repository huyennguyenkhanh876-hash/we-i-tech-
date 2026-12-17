# Module [6] – Trading Signal Support & Backtesting: thuật toán

Code: `src/vn30/m2_6_trading/` (bản chốt v1.1.0, thuần numpy/pandas). Dữ liệu: `data/module6/`. Giao diện: trang
"Tín hiệu và backtest (module 6)" của Web Demo (`src/vn30/m2_6_web_demo/module6.py`). Repo chỉ chứa engine; gói gốc
của nhóm có thêm REST API và SQLite, không đưa vào đây.

## 1. Luồng xử lý

```
VN30 spot 5m (OHLC) ──► indicators.py ──► RSI, MACD, SMA20/50, Ichimoku, ATR ─┐
                                                                             ├─► data_loader.build_grid()
Mô hình 5m BiLSTM (models/forecast/5m) ──► dự báo + tín hiệu thô ────────────┤
VN30F1M 5m (OHLC) ──► giá khớp lệnh, kiểm tra SL/TP ─────────────────────────┘        │
                                                                                      ▼
                         signal_engine: xác nhận ≥ 3/4 chỉ báo, giải thích, kế hoạch SL/TP/khối lượng
                                                                                      │
                                                                                      ▼
                         backtest_engine: AI + 3 chiến lược đối chứng + AI thô (tham chiếu)
```

Lưới quyết định có một dòng cho mỗi nến 5 phút. Tại `decision_time` (lúc nến spot `anchor_time` vừa đóng):
- chỉ báo dùng dữ liệu đến hết nến `anchor_time`;
- lệnh khớp ở giá mở cửa nến VN30F1M bắt đầu tại `decision_time`;
- High/Low/Close của nến đó dùng để kiểm tra SL/TP và định giá vị thế.

## 2. Tín hiệu (`signal_engine.py`)

### 2.1 Tín hiệu thô từ BiLSTM 5 phút

Lấy từ `data/module6/5m_BiLSTM_signals.csv` (đầu ra của `models/forecast/5m/`):

- Δ = P × (exp(r̂_fut) − 1): biến động VN30F1M dự báo (điểm), P là giá futures đã biết.
- C: chi phí khứ hồi quy ra điểm (phí, thuế TNCN, trượt giá 1 tick mỗi chiều). T = C + 0,5 × P / 10.000.
- **BUY** khi Δ > T và VN30 dự báo tăng; **SELL** khi Δ < −T và VN30 dự báo giảm; ngược lại **HOLD**.

### 2.2 Bốn chỉ báo xác nhận (tính trên VN30 spot 5 phút)

| Chỉ báo | Công thức | Xác nhận BUY | Xác nhận SELL |
|---|---|---|---|
| RSI(14) | Wilder: 100 × avg gain / (avg gain + avg loss) | 50 < RSI < 70 | 30 < RSI < 50 |
| MACD(12, 26, 9) | EMA12 − EMA26; đường tín hiệu EMA9 của MACD | MACD > tín hiệu | MACD < tín hiệu |
| MA | SMA20 và SMA50 của giá đóng cửa | SMA20 > SMA50 | SMA20 < SMA50 |
| Ichimoku (9, 26, 52, 26) | Span A = (Tenkan + Kijun)/2, Span B = mid(52), cả hai trễ 26 nến | Giá > đỉnh mây | Giá < đáy mây |

Tín hiệu cuối = tín hiệu thô nếu **số chỉ báo đồng thuận ≥ `min_confirmations`** (mặc định 3), ngược lại HOLD.
Bản v1.1.0 không mở lệnh mới sau **14:15** (`last_entry_time`). Mọi ngưỡng nằm trong `SignalConfig` (`config.py`).

### 2.3 Giải thích và kế hoạch rủi ro

`signal_engine.explain()` ghép câu giải thích từ dự báo của AI (điểm dự báo, ngưỡng chi phí), kết quả từng chỉ báo
kèm giá trị thực, và kế hoạch rủi ro `risk_plan()`: Entry, SL = 1,5 × ATR, TP = 3 × ATR, R/R, số hợp đồng, rủi ro
tính bằng đồng và % vốn (mặc định rủi ro 1% vốn).

## 3. Backtest (`backtest_engine.py`)

### 3.1 Các chiến lược

| ID | Chiến lược | Luật vào lệnh |
|---|---|---|
| `ai_bilstm` | AI-based (BiLSTM + xác nhận) | Tín hiệu BiLSTM đã qua xác nhận ≥ 3/4 chỉ báo |
| `moving_average` | Moving Average | SMA20 cắt lên SMA50 thì mua, cắt xuống thì bán |
| `rsi` | RSI | RSI < 30 thì mua, RSI > 70 thì bán |
| `buy_and_hold` | Buy & Hold | Mua 1 hợp đồng ở nến đầu kỳ, giữ tới nến cuối kỳ |
| `ai_bilstm_raw` | AI thô (tham chiếu) | Tín hiệu thô BiLSTM, không qua xác nhận |

### 3.2 Mô phỏng khớp lệnh

1. Mỗi lần chỉ giữ 1 vị thế; tín hiệu mới khi đang có vị thế bị bỏ qua.
2. Vào lệnh ở giá mở cửa nến VN30F1M kế tiếp, cộng trượt giá `slippage_ticks × 0,1` điểm.
3. Số hợp đồng = min(theo rủi ro, theo ký quỹ, `contract_cap`); ra 0 thì lệnh bị từ chối.
4. Lệnh đóng khi xảy ra điều kiện nào đến trước:
   - chạm **Stop Loss** hoặc **Take Profit**: bản v1.1.0 kiểm tra theo **High/Low** của nến VN30F1M
     (`sl_tp_check="high_low"`); cấu hình như bài báo kiểm tra theo giá đóng cửa (`"close"`);
   - **hết phiên** (không giữ qua đêm) hoặc **hết kỳ backtest**.
5. Sau khi dính Stop Loss, chờ 2 nến (10 phút) mới được mở lệnh mới (`cooldown_bars_after_sl`, bản v1.1.0).
6. `exit_mode="horizon"` đóng lệnh ngay cuối nến vào lệnh, giống mô hình dự báo; chỉ dùng để đối chiếu.

### 3.3 Chi phí

- phí 7.975 đ mỗi chiều cho mỗi hợp đồng: (HNX 2.700 + VSDC 2.550 + môi giới 2.000) × 1,1 VAT;
- thuế TNCN = 0,1% × 17% × giá trị hợp đồng;
- trượt giá 1 tick (0,1 điểm) mỗi chiều;
- phí tài sản thế chấp 100.000 đ cho mỗi tháng có vị thế.

Hằng số nằm đầu `config.py`, đồng bộ với `models/forecast/vn30_forecast_engine.py`.

**Kiểm chứng engine.** Chạy lại đúng luật của mô hình 5 phút (`exit_mode="horizon"`, không xác nhận, không SL/TP)
cho kết quả trùng khớp hoàn toàn với mô hình gốc: PnL ròng −348.772,75 đ, 33 lệnh, tỷ lệ thắng 48,48%, Sharpe theo
ngày −0,33 (`data/module6/forecast_module_replication.json`).

### 3.4 Chỉ số

| Chỉ số | Công thức |
|---|---|
| Total Return | Equity cuối / vốn đầu − 1 |
| Annualized Return | (1 + Total Return)^(252 / N) − 1, N = số phiên trong kỳ |
| Win Rate | Số lệnh có PnL ròng > 0 / tổng số lệnh |
| Max Drawdown | min(Equity_t / max(Equity_≤t) − 1), equity định giá theo từng nến (mark-to-market) |
| Sharpe Ratio | mean(r_ngày) / std(r_ngày) × √252, không trừ lãi suất phi rủi ro |
| Profit Factor | Tổng lãi các lệnh thắng / tổng lỗ các lệnh thua |
| Total Trades | Số lệnh đã đóng |
| Exposure | % thời gian có vị thế |

### 3.5 Kết quả (66 phiên, 03/09–04/12/2026)

Vốn 100 triệu đồng, trượt giá 1 tick, SL 1,5 × ATR, TP 3 × ATR, rủi ro 1% vốn. Bảng tính lại bằng
`compare_strategies()`; Web Demo cũng tính lại mỗi lần chạy, không đọc file kết quả xuất sẵn.

**Bản chốt v1.1.0 (mặc định):**

| Chiến lược | Total Return | Win Rate | Max DD | Sharpe | Profit Factor | Lệnh | Exposure |
|---|---:|---:|---:|---:|---:|---:|---:|
| AI-based (BiLSTM + xác nhận) | **+3,37%** | 58,33% | −1,48% | 1,83 | 2,07 | 12 | 2,85% |
| AI thô (tham chiếu) | +1,03% | 47,37% | −2,34% | 0,60 | 1,16 | 19 | 5,85% |
| Moving Average | −0,58% | 40,43% | −6,13% | −0,19 | 0,96 | 47 | 15,19% |
| RSI | −17,81% | 27,27% | −17,84% | −4,69 | 0,51 | 88 | 33,37% |
| Buy & Hold | −20,55% | 0,00% | −25,86% | −2,34 | 0,00 | 1 | 99,96% |

**Cấu hình như bài báo** (không chặn 14:15, không cooldown, SL/TP theo giá đóng cửa): AI + xác nhận +2,66%
(13 lệnh, thắng 61,54%, Sharpe 1,47, Max DD −1,84%); AI thô +1,56% (21 lệnh).

## 4. Giới hạn cần biết khi đọc kết quả

- **Không phải test độc lập.** 03/09–04/12/2026 cũng là giai đoạn dùng để chọn mô hình 5 phút, nên kết quả của chiến
  lược AI có thiên lệch thuận lợi so với các chiến lược đối chứng.
- **Mẫu nhỏ.** 12 lệnh trong 66 phiên: tỷ lệ thắng 58% chưa có ý nghĩa thống kê.
- **Thị trường giảm.** Giai đoạn đánh giá là thị trường giảm (Buy & Hold −20,55%), chưa kiểm chứng trên thị trường
  tăng hoặc đi ngang.
- **Chỉ báo tính trên spot**, lệnh khớp trên VN30F1M.
- **Buy & Hold chưa điều chỉnh đáo hạn**: dùng chuỗi VN30F1M nối liên tục, chưa tính chi phí roll.
- **Khối lượng bị ký quỹ giới hạn**: với vốn 100 triệu, ký quỹ chỉ đủ 1 hợp đồng.
- **Chi phí là giả định nghiên cứu**, chưa đối chiếu với biểu phí hiện hành của từng công ty chứng khoán.
