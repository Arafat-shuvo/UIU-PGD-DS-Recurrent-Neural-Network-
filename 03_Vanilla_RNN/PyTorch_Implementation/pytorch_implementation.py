"""Vanilla RNN — PyTorch-এ সম্পূর্ণ ক্লাসিফায়ার + ট্রেনিং লুপ।
কাজ: সিকোয়েন্সের গড় কোন দিকে (৪টি ক্লাস: গড়ের মান ৪ ভাগে ভাগ করা)।
"""
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

torch.manual_seed(0)

class RNNClassifier(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes):
        super().__init__()
        self.rnn = nn.RNN(input_size, hidden_size, batch_first=True)
        self.head = nn.Linear(hidden_size, num_classes)
    def forward(self, x):
        _, h_n = self.rnn(x)          # h_n: (layers, batch, hidden)
        return self.head(h_n[-1])     # (batch, classes)

# ডেটা: ক্লাস = সিকোয়েন্স-গড়ের কোয়ান্টাইল (০-৩)
x = torch.randn(2000, 25, 12)
mean = x.mean((1, 2))
y = torch.bucketize(mean, torch.quantile(mean, torch.tensor([0.25, 0.5, 0.75])))
train = DataLoader(TensorDataset(x[:1600], y[:1600]), batch_size=64, shuffle=True)
x_val, y_val = x[1600:], y[1600:]

model = RNNClassifier(12, 32, 4)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)

for epoch in range(15):
    for xb, yb in train:
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(model(xb), yb)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)  # গ্রেডিয়েন্ট ক্লিপিং
        optimizer.step()
    if epoch % 5 == 4:
        with torch.no_grad():
            acc = (model(x_val).argmax(1) == y_val).float().mean().item()
        print(f"epoch {epoch+1:2d}  loss={loss.item():.3f}  val_acc={acc:.3f}")
