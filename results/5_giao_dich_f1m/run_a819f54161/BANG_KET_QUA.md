# Bước 5 – Tín hiệu giao dịch VN30F1M

BiLSTM cho sản phẩm (đặc trưng chọn bằng RF trên Train) + chiến lược BUY/HOLD/SELL trên VN30F1M, Test mới 01/06–04/12/2026

## Thiết kế
Train < 2025-07-01; Val-ES 2025-07-01 → 2026-01-01 (dừng sớm, chọn biến thể); Val-Calibration 2026-01-01 → 2026-03-01; Val-Strategy 2026-03-01 → 2026-06-01 (chọn z); Test 2026-06-01 → 2026-12-05 (chưa dùng ở bất kỳ vòng nào trước).
Mô hình: BiLSTM, tham số khóa từ bước 1 {'lookback': 24, 'hidden': 64, 'dropout': 0.2, 'lr': 0.001}, 5 seed, dự báo = TB các seed.
Biến thể chọn: BiLSTM_full; z* = 0.0; calibration b = 0.1586, độ lệch chuẩn phần dư 13.92 bps.
Chi phí cơ sở mỗi hợp đồng mỗi chiều: phí 7,250đ + trượt giá 1 tick + thuế (giả định, xem cấu hình).

## Đặc trưng chọn bằng Random Forest (chỉ Train)

| feature | group | importance_mean | folds_positive | fixed | selected |
|---|---|---|---|---|---|
| futures.fut_ret | futures | 0.00000028 | 3 | False | True |
| ohlcv.r_low | ohlcv | 0.00000003 | 3 | True | True |
| ohlcv.r_high | ohlcv | 0.00000001 | 2 | True | True |
| futures.basis | futures | 0.00000001 | 3 | False | True |
| ohlcv.r_close | ohlcv | 0.00000001 | 2 | True | True |
| technical.span_b_rel | technical | 0.00000001 | 3 | False | True |
| technical.sma10_rel | technical | 0.00000000 | 3 | False | True |
| futures.fut_log_volume | futures | 0.00000000 | 3 | False | True |
| context.session_frac | context | 0.00000000 | 3 | True | True |
| ohlcv.log_volume | ohlcv | 0.00000000 | 3 | True | True |
| technical.sma20_rel | technical | 0.00000000 | 3 | False | True |
| context.gap_today | context | 0.00000000 | 2 | True | True |
| ohlcv.r_open | ohlcv | 0.00000000 | 2 | True | True |
| technical.sma50_rel | technical | 0.00000000 | 3 | False | False |
| technical.macd_hist_rel | technical | 0.00000000 | 3 | False | False |
| technical.kijun_rel | technical | 0.00000000 | 3 | False | False |
| technical.span_a_rel | technical | 0.00000000 | 2 | False | False |
| technical.tenkan_rel | technical | 0.00000000 | 2 | False | False |
| technical.rsi14 | technical | 0.00000000 | 2 | False | False |
| technical.chikou_mom | technical | 0.00000000 | 2 | False | False |
| technical.macd_signal_rel | technical | 0.00000000 | 2 | False | False |
| futures.is_expiry_day | futures | -0.00000000 | 0 | False | False |
| futures.fut_missing | futures | -0.00000000 | 0 | False | False |
| technical.macd_rel | technical | -0.00000000 | 2 | False | False |

## Dự báo theo đoạn

| model | segment | MAE | RMSE | DA | skill_vs_Naive_pct | n_candles |
|---|---|---|---|---|---|---|
| Naive | Val-ES | 2.4885 | 3.7532 |  | 0.0000 | 5981 |
| Naive | Val-Calibration | 2.4691 | 3.4606 |  | 0.0000 | 1610 |
| Naive | Val-Strategy | 2.1845 | 3.1682 |  | 0.0000 | 2812 |
| Naive | Test | 1.6430 | 2.2627 |  | 0.0000 | 5913 |
| BiLSTM_sel | Val-ES | 2.2693 | 3.4402 | 63.3104 | 8.8092 | 5981 |
| BiLSTM_sel | Val-Calibration | 2.3315 | 3.2228 | 60.1996 | 5.5718 | 1610 |
| BiLSTM_sel | Val-Strategy | 2.1092 | 3.0782 | 61.9523 | 3.4472 | 2812 |
| BiLSTM_sel | Test | 1.5939 | 2.1911 | 59.3835 | 2.9858 | 5913 |
| BiLSTM_full | Val-ES | 2.2642 | 3.4371 | 63.1932 | 9.0127 | 5981 |
| BiLSTM_full | Val-Calibration | 2.3107 | 3.1899 | 60.1996 | 6.4144 | 1610 |
| BiLSTM_full | Val-Strategy | 2.1092 | 3.0714 | 60.7410 | 3.4472 | 2812 |
| BiLSTM_full | Test | 1.5969 | 2.1962 | 59.4343 | 2.8034 | 5913 |
| BiLSTM_sel (từng seed: TB) | Val-ES | 2.2758 | 3.4485 | 62.9251 | 8.5497 | 5981 |
| BiLSTM_sel (từng seed: TB) | Val-Calibration | 2.3385 | 3.2321 | 60.3119 | 5.2895 | 1610 |
| BiLSTM_sel (từng seed: TB) | Val-Strategy | 2.1191 | 3.0889 | 61.4535 | 2.9940 | 2812 |
| BiLSTM_sel (từng seed: TB) | Test | 1.5991 | 2.1973 | 59.2412 | 2.6700 | 5913 |
| BiLSTM_full (từng seed: TB) | Val-ES | 2.2716 | 3.4456 | 62.9017 | 8.7185 | 5981 |
| BiLSTM_full (từng seed: TB) | Val-Calibration | 2.3187 | 3.1992 | 60.5115 | 6.0899 | 1610 |
| BiLSTM_full (từng seed: TB) | Val-Strategy | 2.1183 | 3.0821 | 60.5700 | 3.0303 | 2812 |
| BiLSTM_full (từng seed: TB) | Test | 1.6028 | 2.2037 | 59.0617 | 2.4454 | 5913 |

## Diebold–Mariano trên Test (so với Naive)

| A | B | DM_stat | p_value | mean_diff | A_tot_hon_co_y_nghia | so_seed_A_tot_hon_p<alpha |
|---|---|---|---|---|---|---|
| BiLSTM_sel | Naive | -4.7727 | 0.0000 | -0.0491 | True | 5/5 |
| BiLSTM_full | Naive | -4.4222 | 0.0000 | -0.0461 | True | 5/5 |

## Dự báo hướng F1M (sau calibration)

| segment | F1M_DA_pct | F1M_R2_return | n |
|---|---|---|---|
| Val-Strategy | 49.8506 | -0.0021 | 2678 |
| Test | 50.9230 | 0.0015 | 5634 |

## Chọn z trên Val-Strategy

| z | Net_PnL_VND | Net_Return_pct | Closed_Trades | Daily_Sharpe | Max_Drawdown_pct |
|---|---|---|---|---|---|
| 0.0000 | -4,508,305 | -4.5083 | 12 | -0.7325 | -16.8619 |
| 0.1000 | -5,942,818 | -5.9428 | 7 | -1.2471 | -11.4621 |
| 0.2500 | 0 | 0.0000 | 0 |  | 0.0000 |
| 0.5000 | 0 | 0.0000 | 0 |  | 0.0000 |

## Backtest: mô hình và chuẩn so sánh

| segment | strategy | Net_PnL_VND | Net_Return_pct | Daily_Sharpe | Max_Drawdown_pct | Closed_Trades | Win_Rate_pct | Profit_Factor | Fees_VND | Slippage_VND | Tax_VND | p_mean_daily_pnl_ne_0_NW |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Val-Strategy | BiLSTM_full_z0.0 | -4,508,305 | -4.5083 | -0.7325 | -16.8619 | 12 | 33.3333 | 0.6921 | 217,500 | 300,000 | 480,805 | 0.6855 |
| Val-Strategy | EMA9_21 | 1,998,431 | 1.9984 | 0.4072 | -19.3355 | 161 | 35.4037 | 1.0151 | 4,437,000 | 6,120,000 | 10,114,569 | 0.9335 |
| Val-Strategy | Daily_BuyHold | -8,937,982 | -8.9380 | -0.8928 | -20.7345 | 62 | 56.4516 | 0.8259 | 899,000 | 1,240,000 | 2,048,982 | 0.5701 |
| Val-Strategy | NoTrade | 0 | 0.0000 |  | 0.0000 | 0 |  |  | 0 | 0 | 0 |  |
| Test | BiLSTM_full_z0.0 | -759,511 | -0.7595 | -1.6401 | -2.6812 | 2 | 0.0000 | 0.0000 | 58,000 | 80,000 | 121,511 | 0.2302 |
| Test | EMA9_21 | -10,186,361 | -10.1864 | -0.3676 | -23.2148 | 348 | 34.1954 | 0.9384 | 6,351,000 | 8,760,000 | 14,145,361 | 0.6380 |
| Test | Daily_BuyHold | -32,008,325 | -32.0083 | -1.9446 | -34.7812 | 131 | 42.7481 | 0.6946 | 1,899,500 | 2,620,000 | 4,248,825 | 0.0811 |
| Test | NoTrade | 0 | 0.0000 |  | 0.0000 | 0 |  |  | 0 | 0 | 0 |  |

## Độ nhạy chi phí trên Test

| slippage_ticks_moi_chieu | co_thue | Net_PnL_VND | Net_Return_pct | Closed_Trades | Daily_Sharpe | Max_Drawdown_pct |
|---|---|---|---|---|---|---|
| 0 | True | -9,640,033 | -9.6400 | 11 | -1.7723 | -9.7267 |
| 0 | False | 17,800,000 | 17.8000 | 300 | 1.1051 | -14.2708 |
| 1 | True | -759,511 | -0.7595 | 2 | -1.6401 | -2.6812 |
| 1 | False | 20,651,500 | 20.6515 | 60 | 1.7426 | -11.5354 |
| 2 | True | -168,741 | -0.1687 | 1 | -1.3870 | -0.1687 |
| 2 | False | -9,801,500 | -9.8015 | 5 | -1.9509 | -9.8851 |

## Từng seed (calibration riêng, cùng z*)

| seed | segment | Net_PnL_VND | Net_Return_pct | Closed_Trades | Daily_Sharpe |
|---|---|---|---|---|---|
| 0 | Val-Strategy | -4,307,466 | -4.3075 | 10 | -0.6952 |
| 0 | Test | -759,511 | -0.7595 | 2 | -1.6401 |
| 1 | Val-Strategy | -8,303,263 | -8.3033 | 14 | -1.5954 |
| 1 | Test | -759,511 | -0.7595 | 2 | -1.6401 |
| 2 | Val-Strategy | -8,261,048 | -8.2610 | 15 | -1.5443 |
| 2 | Test | -7,203,622 | -7.2036 | 3 | -1.5293 |
| 3 | Val-Strategy | -5,192,709 | -5.1927 | 9 | -0.9281 |
| 3 | Test | -759,511 | -0.7595 | 2 | -1.6401 |
| 4 | Val-Strategy | -7,926,136 | -7.9261 | 14 | -1.5063 |
| 4 | Test | -3,434,432 | -3.4344 | 4 | -1.8852 |

## Lãi/lỗ theo tháng trên Test

| thang | Net_PnL_VND |
|---|---|
| 2026-06 | 0 |
| 2026-07 | 0 |
| 2026-08 | 0 |
| 2026-09 | 0 |
| 2026-10 | 0 |
| 2026-11 | -630,770 |
| 2026-12 | -128,741 |

## Kết luận
Kiểm định hoán vị chiều tín hiệu: p = 1.0000
QUY TẮC (chốt trước khi chạy Test, configs/5_giao_dich_f1m.yaml):
  Dự báo: BiLSTM tốt hơn Naive khi MAE Test thấp hơn VÀ Diebold–Mariano (|e|, Newey–West) p < 0.05.
  Chiến lược có giá trị khi trên Test, với chi phí cơ sở, đạt CẢ BA: (1) Net PnL > 0 và cao hơn mọi chuẩn (EMA9/21, Buy&Hold trong ngày, NoTrade); (2) lãi/lỗ ngày trung bình khác 0 có ý nghĩa (Newey–West, p < 0.05); (3) kiểm định hoán vị chiều tín hiệu p < 0.05.

Biến thể chọn trên Val-ES: BiLSTM_full (24 đặc trưng). Đạt trên Val-Strategy: KHÔNG (z* = 0.0).
Dự báo Test: MAE BiLSTM_full 1.5969 vs Naive 1.6430; DM p = 0.0000 -> TỐT HƠN Naive có ý nghĩa.
Chiến lược Test: (1) Net PnL -759,511đ (-0.76%), chuẩn tốt nhất 0đ -> KHÔNG; (2) p Newey–West = 0.2302 -> KHÔNG; (3) p hoán vị = 1.0000 -> KHÔNG.
KẾT LUẬN: Chưa đủ bằng chứng chiến lược có giá trị trên Test (không đạt đủ ba điều kiện).
Lưu ý: chiến lược KHÔNG đạt trên Val-Strategy; theo quy tắc, kết quả Test chỉ để tham khảo.
