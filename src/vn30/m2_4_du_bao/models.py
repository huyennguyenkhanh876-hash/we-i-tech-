"""RNN, LSTM, LSTM tương đương tham số, BiLSTM: cùng một lớp, chỉ khác cell và có hai chiều hay không."""
from __future__ import annotations

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence

MODEL_SPECS = {
    "RNN": dict(cell="rnn", bidirectional=False, match_bilstm=False),
    "LSTM": dict(cell="lstm", bidirectional=False, match_bilstm=False),
    "LSTM_matched": dict(cell="lstm", bidirectional=False, match_bilstm=True),
    "BiLSTM": dict(cell="lstm", bidirectional=True, match_bilstm=False),
}
DETERMINISTIC = ["Naive", "ARIMA"]
# Baseline học máy (bước 1b/3b), cài đặt trong tree_models.py
TREE_MODELS = ["LightGBM", "RandomForest"]
ALL_MODELS = DETERMINISTIC + list(MODEL_SPECS) + TREE_MODELS
# BiLSTM của thí nghiệm liền trước (ablation), nạp từ thư mục kết quả của thí nghiệm đó, không train lại.
BASE = "BASE"
REPORT_ORDER = DETERMINISTIC + [BASE] + list(MODEL_SPECS) + TREE_MODELS


class RecurrentRegressor(nn.Module):
    """Mạng hồi quy một tầng, đầu ra là log-return đã chuẩn hóa.

    Dùng packed sequence: chiều xuôi kết thúc ở nến thật cuối cùng của cửa sổ, chiều ngược kết thúc ở nến đầu
    cửa sổ. Cả hai chiều chỉ đọc các nến QUÁ KHỨ trong cửa sổ, không nhìn thấy nến cần dự báo.
    """

    def __init__(self, cell: str, input_dim: int, hidden: int, dropout: float, bidirectional: bool):
        super().__init__()
        rnn_cls = {"rnn": nn.RNN, "lstm": nn.LSTM}[cell]
        self.bidirectional = bidirectional
        self.hidden = hidden
        self.rnn = rnn_cls(input_dim, hidden, num_layers=1, batch_first=True, bidirectional=bidirectional)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(hidden * (2 if bidirectional else 1), 1)

    def forward(self, x, lengths):
        packed = pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False)
        _, h = self.rnn(packed)
        if isinstance(h, tuple):
            h = h[0]
        z = torch.cat([h[-2], h[-1]], dim=-1) if self.bidirectional else h[-1]
        return self.head(self.dropout(z)).squeeze(-1)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


_MATCH_CACHE: dict = {}


def matched_hidden(h_bi: int, input_dim: int) -> int:
    """Hidden của LSTM một chiều sao cho số tham số gần nhất với BiLSTM hidden h_bi."""
    key = (h_bi, input_dim)
    if key not in _MATCH_CACHE:
        target = count_params(RecurrentRegressor("lstm", input_dim, h_bi, 0.0, True))
        _MATCH_CACHE[key] = min(
            range(h_bi, 3 * h_bi + 1),
            key=lambda k: abs(count_params(RecurrentRegressor("lstm", input_dim, k, 0.0, False)) - target))
    return _MATCH_CACHE[key]


def build_model(name: str, hp: dict, input_dim: int) -> RecurrentRegressor:
    spec = MODEL_SPECS[name]
    hidden = matched_hidden(hp["hidden"], input_dim) if spec["match_bilstm"] else hp["hidden"]
    return RecurrentRegressor(spec["cell"], input_dim, hidden, hp["dropout"], spec["bidirectional"])
