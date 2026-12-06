# Bước 5 – Tín hiệu giao dịch VN30F1M

BiLSTM cho sản phẩm (đặc trưng chọn bằng RF trên Train) + chiến lược BUY/HOLD/SELL trên VN30F1M, Test mới 01/06–04/12/2026

## Thiết kế
Train < 2025-07-01; Val-ES 2025-07-01 → 2026-01-01 (dừng sớm, chọn biến thể); Val-Calibration 2026-01-01 → 2026-03-01; Val-Strategy 2026-03-01 → 2026-06-01 (chọn z); Test 2026-06-01 → 2026-12-05 (chưa dùng ở bất kỳ vòng nào trước).
Mô hình: BiLSTM, tham số khóa từ bước 1 {'lookback': 24, 'hidden': 64, 'dropout': 0.2, 'lr': 0.001}, 5 seed, dự báo = TB các seed.
Biến thể chọn: BiLSTM_full; z* = 0.0; calibration b = 0.1585, độ lệch chuẩn phần dư 13.92 bps.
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
| BiLSTM_sel | Val-ES | 2.2692 | 3.4400 | 63.3104 | 8.8152 | 5981 |
| BiLSTM_sel | Val-Calibration | 2.3314 | 3.2212 | 60.2620 | 5.5779 | 1610 |
| BiLSTM_sel | Val-Strategy | 2.1099 | 3.0787 | 61.8098 | 3.4165 | 2812 |
| BiLSTM_sel | Test | 1.5940 | 2.1909 | 59.3496 | 2.9788 | 5913 |
| BiLSTM_full | Val-ES | 2.2639 | 3.4365 | 63.1764 | 9.0253 | 5981 |
| BiLSTM_full | Val-Calibration | 2.3112 | 3.1894 | 60.0749 | 6.3935 | 1610 |
| BiLSTM_full | Val-Strategy | 2.1108 | 3.0723 | 60.4560 | 3.3739 | 2812 |
| BiLSTM_full | Test | 1.5973 | 2.1963 | 59.3835 | 2.7787 | 5913 |
| BiLSTM_sel (từng seed: TB) | Val-ES | 2.2753 | 3.4479 | 62.9151 | 8.5689 | 5981 |
| BiLSTM_sel (từng seed: TB) | Val-Calibration | 2.3380 | 3.2299 | 60.2994 | 5.3118 | 1610 |
| BiLSTM_sel (từng seed: TB) | Val-Strategy | 2.1193 | 3.0889 | 61.4393 | 2.9836 | 2812 |
| BiLSTM_sel (từng seed: TB) | Test | 1.5989 | 2.1967 | 59.2412 | 2.6843 | 5913 |
| BiLSTM_full (từng seed: TB) | Val-ES | 2.2712 | 3.4449 | 62.9318 | 8.7319 | 5981 |
| BiLSTM_full (từng seed: TB) | Val-Calibration | 2.3188 | 3.1985 | 60.4741 | 6.0881 | 1610 |
| BiLSTM_full (từng seed: TB) | Val-Strategy | 2.1199 | 3.0828 | 60.5629 | 2.9559 | 2812 |
| BiLSTM_full (từng seed: TB) | Test | 1.6033 | 2.2038 | 59.0549 | 2.4110 | 5913 |

## Diebold–Mariano trên Test (so với Naive)

| A | B | DM_stat | p_value | mean_diff | A_tot_hon_co_y_nghia | so_seed_A_tot_hon_p<alpha |
|---|---|---|---|---|---|---|
| BiLSTM_sel | Naive | -4.7461 | 0.0000 | -0.0489 | True | 5/5 |
| BiLSTM_full | Naive | -4.3705 | 0.0000 | -0.0457 | True | 5/5 |

## Dự báo hướng F1M (sau calibration)

| segment | F1M_DA_pct | F1M_R2_return | n |
|---|---|---|---|
| Val-Strategy | 49.7386 | -0.0022 | 2678 |
| Test | 50.9585 | 0.0015 | 5634 |

## Chọn z trên Val-Strategy

| z | Net_PnL_VND | Net_Return_pct | Closed_Trades | Daily_Sharpe | Max_Drawdown_pct |
|---|---|---|---|---|---|
| 0.0000 | -8,237,174 | -8.2372 | 13 | -1.5813 | -16.8619 |
| 0.1000 | -5,942,818 | -5.9428 | 7 | -1.2471 | -11.4621 |
| 0.2500 | 0 | 0.0000 | 0 |  | 0.0000 |
| 0.5000 | 0 | 0.0000 | 0 |  | 0.0000 |

## Backtest: mô hình và chuẩn so sánh

| segment | strategy | Net_PnL_VND | Net_Return_pct | Daily_Sharpe | Max_Drawdown_pct | Closed_Trades | Win_Rate_pct | Profit_Factor | Fees_VND | Slippage_VND | Tax_VND | p_mean_daily_pnl_ne_0_NW |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Val-Strategy | BiLSTM_full_z0.0 | -8,237,174 | -8.2372 | -1.5813 | -16.8619 | 13 | 30.7692 | 0.5020 | 232,000 | 320,000 | 515,174 | 0.4289 |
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
| 0 | False | 30,202,500 | 30.2025 | 296 | 1.6124 | -13.8040 |
| 1 | True | -759,511 | -0.7595 | 2 | -1.6401 | -2.6812 |
| 1 | False | 17,153,500 | 17.1535 | 62 | 1.4672 | -12.7259 |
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
| 3 | Val-Strategy | -5,393,228 | -5.3932 | 11 | -0.9677 |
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
Dự báo Test: MAE BiLSTM_full 1.5973 vs Naive 1.6430; DM p = 0.0000 -> TỐT HƠN Naive có ý nghĩa.
Chiến lược Test: (1) Net PnL -759,511đ (-0.76%), chuẩn tốt nhất 0đ -> KHÔNG; (2) p Newey–West = 0.2302 -> KHÔNG; (3) p hoán vị = 1.0000 -> KHÔNG.
KẾT LUẬN: Chưa đủ bằng chứng chiến lược có giá trị trên Test (không đạt đủ ba điều kiện).
Lưu ý: chiến lược KHÔNG đạt trên Val-Strategy; theo quy tắc, kết quả Test chỉ để tham khảo.
