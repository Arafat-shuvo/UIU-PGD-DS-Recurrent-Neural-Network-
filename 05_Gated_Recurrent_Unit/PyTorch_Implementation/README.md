# GRU in PyTorch

## Sequence classifier

~~~python
import torch
from torch import nn

class GRUClassifier(nn.Module):
    def __init__(self, input_size, hidden_size, classes, layers=1):
        super().__init__()
        self.gru = nn.GRU(
            input_size, hidden_size, num_layers=layers,
            batch_first=True,
            dropout=0.2 if layers > 1 else 0.0
        )
        self.head = nn.Linear(hidden_size, classes)

    def forward(self, x):
        _, h_n = self.gru(x)
        return self.head(h_n[-1])

model = GRUClassifier(10, 64, 3, layers=2)
x = torch.randn(32, 40, 10)
assert model(x).shape == (32, 3)
~~~

## Shapes

For a unidirectional model: output is \((B,T,H)\), h_n is \((L,B,H)\). There is no cell-state output. For bidirectional GRU, output width is \(2H\) and h_n first dimension is \(2L\). batch_first does not alter hidden-state layout.

## Training loop

~~~python
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

for x, target in train_loader:
    optimizer.zero_grad(set_to_none=True)
    loss = criterion(model(x), target)
    loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
~~~

## Fair evaluation

Keep data splits, scaling, sequence length, batch size, metrics and tuning budget consistent when comparing GRU with LSTM. Report parameter count and runtime alongside predictive metrics.

- [Official PyTorch GRU documentation](https://pytorch.org/docs/stable/generated/torch.nn.GRU.html)
