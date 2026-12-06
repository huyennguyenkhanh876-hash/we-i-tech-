# Bước 5b – Tín hiệu giao dịch VN30F1M, lookback 200 nến

Như bước 5, chỉ đổi cửa sổ: 200 nến liền trước, được lấy qua các phiên trước (ý tưởng từ bản BiLSTM H05)

## Thiết kế
Train < 2025-07-01; Val-ES 2025-07-01 → 2026-01-01 (dừng sớm, chọn biến thể); Val-Calibration 2026-01-01 → 2026-03-01; Val-Strategy 2026-03-01 → 2026-06-01 (chọn z); Test 2026-06-01 → 2026-12-05 (chưa dùng ở bất kỳ vòng nào trước).
Mô hình: BiLSTM, tham số khóa từ bước 1 {'lookback': 200, 'hidden': 64, 'dropout': 0.2, 'lr': 0.001}, 5 seed, dự báo = TB các seed.
Biến thể chọn: BiLSTM_full; z* = 0.0; calibration b = 0.1260, độ lệch chuẩn phần dư 13.93 bps.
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
| futures.fut_missing | futures | -0.00000000 | 0 | False | False |
| futures.is_expiry_day | futures | -0.00000000 | 0 | False | False |
| technical.macd_rel | technical | -0.00000000 | 2 | False | False |

## Dự báo theo đoạn

| model | segment | MAE | RMSE | DA | skill_vs_Naive_pct | n_candles |
|---|---|---|---|---|---|---|
| Naive | Val-ES | 2.4885 | 3.7532 |  | 0.0000 | 5981 |
| Naive | Val-Calibration | 2.4691 | 3.4606 |  | 0.0000 | 1610 |
| Naive | Val-Strategy | 2.1845 | 3.1682 |  | 0.0000 | 2812 |
| Naive | Test | 1.6430 | 2.2627 |  | 0.0000 | 5913 |
| BiLSTM_sel | Val-ES | 2.2681 | 3.4384 | 63.4780 | 8.8561 | 5981 |
| BiLSTM_sel | Val-Calibration | 2.3381 | 3.2288 | 60.6987 | 5.3045 | 1610 |
| BiLSTM_sel | Val-Strategy | 2.1113 | 3.0812 | 61.8454 | 3.3520 | 2812 |
| BiLSTM_sel | Test | 1.5894 | 2.1849 | 59.6375 | 3.2626 | 5913 |
| BiLSTM_full | Val-ES | 2.2651 | 3.4402 | 63.0759 | 8.9773 | 5981 |
| BiLSTM_full | Val-Calibration | 2.3182 | 3.1979 | 61.0106 | 6.1103 | 1610 |
| BiLSTM_full | Val-Strategy | 2.1142 | 3.0885 | 60.8835 | 3.2197 | 2812 |
| BiLSTM_full | Test | 1.5975 | 2.1924 | 59.0617 | 2.7681 | 5913 |
| BiLSTM_sel (từng seed: TB) | Val-ES | 2.2747 | 3.4473 | 63.0390 | 8.5923 | 5981 |
| BiLSTM_sel (từng seed: TB) | Val-Calibration | 2.3457 | 3.2384 | 60.4117 | 4.9983 | 1610 |
| BiLSTM_sel (từng seed: TB) | Val-Strategy | 2.1216 | 3.0923 | 61.3609 | 2.8808 | 2812 |
| BiLSTM_sel (từng seed: TB) | Test | 1.5952 | 2.1917 | 59.2175 | 2.9058 | 5913 |
| BiLSTM_full (từng seed: TB) | Val-ES | 2.2728 | 3.4490 | 62.9017 | 8.6703 | 5981 |
| BiLSTM_full (từng seed: TB) | Val-Calibration | 2.3261 | 3.2078 | 60.5365 | 5.7937 | 1610 |
| BiLSTM_full (từng seed: TB) | Val-Strategy | 2.1248 | 3.0995 | 61.0545 | 2.7327 | 2812 |
| BiLSTM_full (từng seed: TB) | Test | 1.6029 | 2.2000 | 59.0786 | 2.4351 | 5913 |

## Diebold–Mariano trên Test (so với Naive)

| A | B | DM_stat | p_value | mean_diff | A_tot_hon_co_y_nghia | so_seed_A_tot_hon_p<alpha |
|---|---|---|---|---|---|---|
| BiLSTM_sel | Naive | -5.1191 | 0.0000 | -0.0536 | True | 5/5 |
| BiLSTM_full | Naive | -4.3469 | 0.0000 | -0.0455 | True | 5/5 |

## Dự báo hướng F1M (sau calibration)

| segment | F1M_DA_pct | F1M_R2_return | n |
|---|---|---|---|
| Val-Strategy | 49.6266 | -0.0013 | 2678 |
| Test | 51.1537 | 0.0020 | 5634 |

## Chọn z trên Val-Strategy

| z | Net_PnL_VND | Net_Return_pct | Closed_Trades | Daily_Sharpe | Max_Drawdown_pct |
|---|---|---|---|---|---|
| 0.0000 | -5,942,818 | -5.9428 | 7 | -1.2471 | -11.4621 |
| 0.1000 | 0 | 0.0000 | 0 |  | 0.0000 |
| 0.2500 | 0 | 0.0000 | 0 |  | 0.0000 |
| 0.5000 | 0 | 0.0000 | 0 |  | 0.0000 |

## Backtest: mô hình và chuẩn so sánh

| segment | strategy | Net_PnL_VND | Net_Return_pct | Daily_Sharpe | Max_Drawdown_pct | Closed_Trades | Win_Rate_pct | Profit_Factor | Fees_VND | Slippage_VND | Tax_VND | p_mean_daily_pnl_ne_0_NW |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Val-Strategy | BiLSTM_full_z0.0 | -5,942,818 | -5.9428 | -1.2471 | -11.4621 | 7 | 14.2857 | 0.3727 | 116,000 | 160,000 | 256,818 | 0.5072 |
| Val-Strategy | EMA9_21 | 1,998,431 | 1.9984 | 0.4072 | -19.3355 | 161 | 35.4037 | 1.0151 | 4,437,000 | 6,120,000 | 10,114,569 | 0.9335 |
| Val-Strategy | Daily_BuyHold | -8,937,982 | -8.9380 | -0.8928 | -20.7345 | 62 | 56.4516 | 0.8259 | 899,000 | 1,240,000 | 2,048,982 | 0.5701 |
| Val-Strategy | NoTrade | 0 | 0.0000 |  | 0.0000 | 0 |  |  | 0 | 0 | 0 |  |
| Test | BiLSTM_full_z0.0 | 0 | 0.0000 |  | 0.0000 | 0 |  |  | 0 | 0 | 0 |  |
| Test | EMA9_21 | -10,186,361 | -10.1864 | -0.3676 | -23.2148 | 348 | 34.1954 | 0.9384 | 6,351,000 | 8,760,000 | 14,145,361 | 0.6380 |
| Test | Daily_BuyHold | -32,008,325 | -32.0083 | -1.9446 | -34.7812 | 131 | 42.7481 | 0.6946 | 1,899,500 | 2,620,000 | 4,248,825 | 0.0811 |
| Test | NoTrade | 0 | 0.0000 |  | 0.0000 | 0 |  |  | 0 | 0 | 0 |  |

## Độ nhạy chi phí trên Test

| slippage_ticks_moi_chieu | co_thue | Net_PnL_VND | Net_Return_pct | Closed_Trades | Daily_Sharpe | Max_Drawdown_pct |
|---|---|---|---|---|---|---|
| 0 | True | -11,195,564 | -11.1956 | 5 | -2.1974 | -11.6838 |
| 0 | False | 35,181,000 | 35.1810 | 201 | 1.8353 | -18.7225 |
| 1 | True | 0 | 0.0000 | 0 |  | 0.0000 |
| 1 | False | -9,498,000 | -9.4980 | 20 | -1.3525 | -11.4602 |
| 2 | True | 0 | 0.0000 | 0 |  | 0.0000 |
| 2 | False | -718,000 | -0.7180 | 2 | -1.6130 | -2.6509 |

## Từng seed (calibration riêng, cùng z*)

| seed | segment | Net_PnL_VND | Net_Return_pct | Closed_Trades | Daily_Sharpe |
|---|---|---|---|---|---|
| 0 | Val-Strategy | -5,811,683 | -5.8117 | 5 | -1.2168 |
| 0 | Test | 0 | 0.0000 | 0 |  |
| 1 | Val-Strategy | -6,009,227 | -6.0092 | 8 | -1.2624 |
| 1 | Test | 0 | 0.0000 | 0 |  |
| 2 | Val-Strategy | -9,273,951 | -9.2740 | 9 | -1.9254 |
| 2 | Test | -630,770 | -0.6308 | 1 | -1.3870 |
| 3 | Val-Strategy | -4,777,975 | -4.7780 | 5 | -0.9982 |
| 3 | Test | 0 | 0.0000 | 0 |  |
| 4 | Val-Strategy | -1,966,485 | -1.9665 | 6 | -0.3138 |
| 4 | Test | -128,741 | -0.1287 | 1 | -1.3870 |

## Lãi/lỗ theo tháng trên Test

| thang | Net_PnL_VND |
|---|---|
| 2026-06 | 0.0000 |
| 2026-07 | 0.0000 |
| 2026-08 | 0.0000 |
| 2026-09 | 0.0000 |
| 2026-10 | 0.0000 |
| 2026-11 | 0.0000 |
| 2026-12 | 0.0000 |

## Kết luận
Kiểm định hoán vị chiều tín hiệu: p = nan
QUY TẮC (chốt trước khi chạy Test, configs/5b_giao_dich_f1m_lookback200.yaml):
  Dự báo: BiLSTM tốt hơn Naive khi MAE Test thấp hơn VÀ Diebold–Mariano (|e|, Newey–West) p < 0.05.
  Chiến lược có giá trị khi trên Test, với chi phí cơ sở, đạt CẢ BA: (1) Net PnL > 0 và cao hơn mọi chuẩn (EMA9/21, Buy&Hold trong ngày, NoTrade); (2) lãi/lỗ ngày trung bình khác 0 có ý nghĩa (Newey–West, p < 0.05); (3) kiểm định hoán vị chiều tín hiệu p < 0.05.

Biến thể chọn trên Val-ES: BiLSTM_full (24 đặc trưng). Đạt trên Val-Strategy: KHÔNG (z* = 0.0).
Dự báo Test: MAE BiLSTM_full 1.5975 vs Naive 1.6430; DM p = 0.0000 -> TỐT HƠN Naive có ý nghĩa.
Chiến lược Test: (1) Net PnL 0đ (+0.00%), chuẩn tốt nhất 0đ -> KHÔNG; (2) p Newey–West = nan -> KHÔNG; (3) p hoán vị = nan -> KHÔNG.
KẾT LUẬN: Chưa đủ bằng chứng chiến lược có giá trị trên Test (không đạt đủ ba điều kiện).
Lưu ý: chiến lược KHÔNG đạt trên Val-Strategy; theo quy tắc, kết quả Test chỉ để tham khảo.
