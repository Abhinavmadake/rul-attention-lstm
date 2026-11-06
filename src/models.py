import torch
from torch import nn

MODEL_NAMES = [
    "lstm_last",
    "lstm_flatten",
    "lstm_attention",
    "lstm_fusion",
    "lstm_attention_fusion",
    "cnn_lstm",
]


class TimeFeatureAttention(nn.Module):
    """Eqs. (3)-(5): scores from each hidden unit's time series, softmax over time steps."""

    def __init__(self, time_steps):
        super().__init__()
        self.score = nn.Linear(time_steps, time_steps)

    def forward(self, hidden):
        scores = self.score(hidden.transpose(1, 2))
        weights = torch.softmax(scores, dim=-1).transpose(1, 2)
        return hidden * weights, weights


class RULModel(nn.Module):
    def __init__(
        self,
        n_channels,
        time_steps,
        hand_size=0,
        hidden=50,
        fc_sizes=(50, 10),
        hand_hidden=10,
        dropout=0.5,
        pooling="last",
        attention=False,
        fusion=False,
        cnn_channels=0,
    ):
        super().__init__()
        self.pooling = pooling
        self.conv = None
        lstm_input = n_channels
        if cnn_channels:
            self.conv = nn.Sequential(
                nn.Conv1d(n_channels, cnn_channels, kernel_size=3, padding=1), nn.ReLU()
            )
            lstm_input = cnn_channels
        self.lstm = nn.LSTM(lstm_input, hidden, batch_first=True)
        self.attention = TimeFeatureAttention(time_steps) if attention else None
        pooled_size = hidden * time_steps if pooling == "flatten" else hidden
        self.fc1 = nn.Linear(pooled_size, fc_sizes[0])
        self.fc2 = nn.Linear(fc_sizes[0], fc_sizes[1])
        self.hand_fc = nn.Linear(hand_size, hand_hidden) if fusion else None
        self.dropout = nn.Dropout(dropout)
        self.regression = nn.Linear(fc_sizes[1] + (hand_hidden if fusion else 0), 1)
        self._init_weights()

    def _init_weights(self):
        for name, parameter in self.lstm.named_parameters():
            if "weight_ih" in name:
                nn.init.xavier_uniform_(parameter)
            elif "weight_hh" in name:
                nn.init.orthogonal_(parameter)
            else:
                nn.init.zeros_(parameter)
        hidden = self.lstm.hidden_size
        self.lstm.bias_ih_l0.data[hidden : 2 * hidden] = 1.0
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, inputs, hand=None, return_attention=False):
        if self.conv is not None:
            inputs = self.conv(inputs.transpose(1, 2)).transpose(1, 2)
        hidden, _ = self.lstm(inputs)
        weights = None
        if self.attention is not None:
            hidden, weights = self.attention(hidden)
        pooled = hidden.flatten(1) if self.pooling == "flatten" else hidden[:, -1]
        learned = torch.relu(self.fc1(pooled))
        learned = torch.relu(self.fc2(self.dropout(learned)))
        if self.hand_fc is not None:
            learned = torch.cat([learned, torch.relu(self.hand_fc(hand))], dim=1)
        output = self.regression(self.dropout(learned)).squeeze(1)
        return (output, weights) if return_attention else output


def build_model(name, n_channels, time_steps, hand_size, model_cfg, dropout=None):
    variants = {
        "lstm_last": dict(pooling="last"),
        "lstm_flatten": dict(pooling="flatten"),
        "lstm_attention": dict(pooling="flatten", attention=True),
        "lstm_fusion": dict(pooling="last", fusion=True),
        "lstm_attention_fusion": dict(pooling="flatten", attention=True, fusion=True),
        "cnn_lstm": dict(pooling="last", cnn_channels=model_cfg["cnn_channels"]),
    }
    return RULModel(
        n_channels,
        time_steps,
        hand_size=hand_size,
        hidden=model_cfg["hidden"],
        fc_sizes=tuple(model_cfg["fc_sizes"]),
        hand_hidden=model_cfg["hand_hidden"],
        dropout=model_cfg["dropout"] if dropout is None else dropout,
        **variants[name],
    )


def count_parameters(model):
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
