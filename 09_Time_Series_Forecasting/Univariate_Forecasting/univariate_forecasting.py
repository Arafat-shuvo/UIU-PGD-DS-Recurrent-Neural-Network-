"""Univariate Forecasting — একটিমাত্র ভেরিয়েবল (এখানে sine + noise) থেকে পরের মান অনুমান।
তুলনার জন্য 'naive' বেসলাইন: পরের মান = আগের মান।
"""
import torch
from torch import nn

torch.manual_seed(0)
t = torch.arange(1000, dtype=torch.float32)
series = (torch.sin(t / 10) + 0.1 * torch.randn(1000)).unsqueeze(1)

split = 800
mu, sd = series[:split].mean(), series[:split].std()   # শুধু train থেকে
series = (series - mu) / sd

def windows(s, w):
    X = torch.stack([s[i : i + w] for i in range(len(s) - w)])
    return X, s[w:]
X_tr, y_tr = windows(series[:split], 20)
X_te, y_te = windows(series[split - 20 :], 20)          # test-এর প্রথম উইন্ডো train-এর শেষ অংশ ব্যবহার করে

class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.rnn = nn.GRU(1, 32, batch_first=True)
        self.fc = nn.Linear(32, 1)
    def forward(self, x):
        _, h = self.rnn(x)
        return self.fc(h[-1])

m = Model(); opt = torch.optim.Adam(m.parameters(), lr=5e-3)
for _ in range(200):
    opt.zero_grad()
    nn.functional.mse_loss(m(X_tr), y_tr).backward()
    opt.step()

with torch.no_grad():
    mae_model = (m(X_te) - y_te).abs().mean().item()
mae_naive = (X_te[:, -1] - y_te).abs().mean().item()     # naive বেসলাইন
print(f"মডেল MAE = {mae_model:.4f} | naive MAE = {mae_naive:.4f}")
