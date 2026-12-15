"""Engine của module [6] Trading Signal Support & Backtesting (bản chốt v1.1.0).

Lấy nguyên thuật toán từ gói Trading_Signal_And_Backtesting của nhóm (thuần numpy/pandas): tín hiệu BiLSTM H05
+ 4 chỉ báo xác nhận, quản trị rủi ro theo ATR và backtest VN30F1M. Không gồm API/SQLite/train.
Tệp dữ liệu được trỏ bằng `configure(data_dir=..., results_dir=...)` khi nhúng vào repo khác.
"""
from .config import (BacktestConfig, RiskConfig, SignalConfig, __version__, configure,
                     load_default_config)
from .data_loader import build_grid, filter_period, load_ai_signals, load_futures, load_spot
from .indicators import compute_all
from .signal_engine import generate_signals, risk_plan
from .strategies import ALL_STRATEGIES, REFERENCE_STRATEGIES, STRATEGIES
from .backtest_engine import (BacktestResult, compare_strategies, comparison_table, run_backtest)

__all__ = [
    "BacktestConfig", "RiskConfig", "SignalConfig", "configure", "load_default_config",
    "build_grid", "filter_period", "load_spot", "load_futures", "load_ai_signals",
    "compute_all", "generate_signals", "risk_plan", "run_backtest", "compare_strategies",
    "comparison_table", "BacktestResult", "STRATEGIES", "REFERENCE_STRATEGIES", "ALL_STRATEGIES",
    "__version__",
]
