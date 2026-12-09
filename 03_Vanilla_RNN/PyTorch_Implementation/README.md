# Vanilla RNN with PyTorch

## Sequence classifier

~~~python
import torch
from torch import nn

class RNNClassifier(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes):
        super().__init__()
        self.rnn = nn.RNN(input_size, hidden_size, batch_first=True)
        self.head = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        _, h_n = self.rnn(x)       # h_n: (layers, batch, hidden)
        return self.head(h_n[-1])  # (batch, classes)

model = RNNClassifier(12, 32, 4)
x = torch.randn(16, 25, 12)
assert model(x).shape == (16, 4)
~~~

## Training loop

~~~python
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

for x, labels in train_loader:
    optimizer.zero_grad(set_to_none=True)
    loss = criterion(model(x), labels)
    loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    optimizer.step()
~~~

## Shape notes

With batch_first=True, input/output use \((B,T,\cdot)\). Hidden state remains \((L,B,H)\); batch_first does not change hidden-state layout.

## Experiment checklist

- Compare hidden widths 32, 64, 128 with identical splits.
- Report parameter count, runtime, validation loss and macro-F1.
- Keep preprocessing and tuning budget consistent against LSTM/GRU.
- For padded variable-length data, use packing or masking.
- [Official PyTorch RNN documentation](https://pytorch.org/docs/stable/generated/torch.nn.RNN.html)
