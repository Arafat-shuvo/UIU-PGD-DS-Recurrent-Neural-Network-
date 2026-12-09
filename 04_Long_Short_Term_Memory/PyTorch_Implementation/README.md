# LSTM in PyTorch

## Sequence classifier

~~~python
import torch
from torch import nn

class LSTMClassifier(nn.Module):
    def __init__(self, input_size, hidden_size, classes, layers=1):
        super().__init__()
        self.encoder = nn.LSTM(
            input_size, hidden_size, num_layers=layers,
            batch_first=True,
            dropout=0.2 if layers > 1 else 0.0
        )
        self.head = nn.Linear(hidden_size, classes)

    def forward(self, x):
        _, (h_n, c_n) = self.encoder(x)
        return self.head(h_n[-1])

model = LSTMClassifier(10, 64, 3, layers=2)
x = torch.randn(32, 40, 10)
assert model(x).shape == (32, 3)
~~~

## Forecasting head

~~~python
class LSTMForecaster(nn.Module):
    def __init__(self, features, hidden=64, horizon=1):
        super().__init__()
        self.lstm = nn.LSTM(features, hidden, batch_first=True)
        self.head = nn.Linear(hidden, horizon)

    def forward(self, x):
        sequence, _ = self.lstm(x)
        return self.head(sequence[:, -1])
~~~

## Shapes

For unidirectional \(L\)-layer model: output \((B,T,H)\), h_n \((L,B,H)\), c_n \((L,B,H)\). Bidirectional doubles the direction dimension. batch_first does not change h_n/c_n layout.

## Good practice

- Fit scalers on training data only.
- Use chronological splits for forecasting.
- Compare with GRU and naive baselines.
- Tune layers, hidden width, dropout and learning rate.
- [Official PyTorch LSTM documentation](https://pytorch.org/docs/stable/generated/torch.nn.LSTM.html)
