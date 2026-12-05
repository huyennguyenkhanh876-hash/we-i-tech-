"""Môđun 2.4 (Thuyết minh): dự báo chỉ số VN30 – thiết kế và thực nghiệm mô hình.

- models.py, train.py, arima.py: RNN, LSTM, LSTM tương đương tham số, BiLSTM, ARIMA; khung train chung.
- pipeline.py: thí nghiệm bước 1–4 (chọn tham số trên Validation, nhiều seed, TEST_LOCK, walk-forward, ablation).
- metrics.py, stats_tests.py, report.py: MAE/RMSE/MAPE/DA, Diebold–Mariano, McNemar, bảng kết quả.
- feature_selection.py: chọn đặc trưng bằng Random Forest chỉ trên Train (bước 5).
"""
