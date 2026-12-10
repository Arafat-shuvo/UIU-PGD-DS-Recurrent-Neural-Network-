"""LSTM Forecasting — LSTM দিয়ে মাল্টি-স্টেপ (পরবর্তী ৫ ধাপ) পূর্বাভাস।
ধাপ: ডেটা বানানো → temporal split → scaler (শুধু train) → উইন্ডো → ট্রেন → test MAE।
"""
import torch
from torch import nn

torch.manual_seed(0)
t = torch.arange(1500, dtype=torch.float32)
series = (torch.sin(t / 12) + 0.5 * torch.sin(t / 5) + 0.1 * torch.randn(1500)).unsqueeze(1)

split = 1200                                   # প্রথম ১২০০ ধাপ train, বাকি test
mu, sd = series[:split].mean(), series[:split].std()
series = (series - mu) / sd

W, HZ = 30, 5                                  # ইনপুট উইন্ডো ৩০, পূর্বাভাস ৫ ধাপ
def windows(s):
    X = torch.stack([s[i : i + W] for i in range(len(s) - W - HZ + 1)])
    y = torch.stack([s[i + W : i + W + HZ, 0] for i in range(len(s) - W - HZ + 1)])
    return X, y                                 # y: (n, HZ)
X_tr, y_tr = windows(series[:split])
X_te, y_te = windows(series[split - W :])

class Forecaster(nn.Module):
    def __init__(self):
        super().__init__()
        self.rnn = nn.LSTM(1, 48, batch_first=True)
        self.fc = nn.Linear(48, HZ)             # শেষ hidden থেকে একসাথে ৫ ধাপ
    def forward(self, x):
        out, _ = self.rnn(x)
        return self.fc(out[:, -1])

m = Forecaster(); opt = torch.optim.Adam(m.parameters(), lr=3e-3)
for epoch in range(300):
    idx = torch.randint(0, len(X_tr), (128,))   # মিনি-ব্যাচ
    opt.zero_grad()
    loss = nn.functional.mse_loss(m(X_tr[idx]), y_tr[idx])
    loss.backward()
    nn.utils.clip_grad_norm_(m.parameters(), 1.0)
    opt.step()
    if epoch % 100 == 99:
        print(f"step {epoch+1}  train MSE={loss.item():.4f}")

with torch.no_grad():
    mae = (m(X_te) - y_te).abs().mean().item() * sd.item()   # আসল স্কেলে MAE
    naive = (X_te[:, -1, 0:1] - y_te).abs().mean().item() * sd.item()
print(f"test MAE = {mae:.4f} | naive (শেষ মান পুনরাবৃত্তি) MAE = {naive:.4f}")
