"""প্রজেক্ট: বিদ্যুৎ খরচ পূর্বাভাস (কৃত্রিম ঘণ্টাভিত্তিক ডেটা)।
ডেটা: দৈনিক + সাপ্তাহিক ঋতুভিত্তিক খরচ + তাপমাত্রা প্রভাব। আসল ডেটা (যেমন UCI Household Power) দিলে একই পাইপলাইন চলবে।
পাইপলাইন: ডেটা → temporal split → scaler (শুধু train) → ৪৮ ঘণ্টার উইন্ডো → LSTM → পরের ঘণ্টা।
বেসলাইন: seasonal-naive (২৪ ঘণ্টা আগের মান)।
"""
import math
import torch
from torch import nn

torch.manual_seed(0)
N = 24 * 7 * 20                                   # ২০ সপ্তাহ
h = torch.arange(N, dtype=torch.float32)
temp = 20 + 8 * torch.sin(2 * math.pi * h / 24 - 2) + torch.randn(N)
load = (50 + 20 * torch.sin(2 * math.pi * h / 24)            # দৈনিক চক্র
        + 8 * torch.sin(2 * math.pi * h / (24 * 7))         # সাপ্তাহিক চক্র
        + 0.8 * (temp - 20).abs() + 2 * torch.randn(N))     # তাপমাত্রা প্রভাব + noise
data = torch.stack([load, temp], 1)                          # (N, 2)

split = int(N * 0.8)
mu, sd = data[:split].mean(0), data[:split].std(0)           # শুধু train থেকে
z = (data - mu) / sd

W = 48
X = torch.stack([z[i : i + W] for i in range(N - W)]); y = z[W:, 0:1]
X_tr, y_tr, X_te, y_te = X[: split - W], y[: split - W], X[split - W :], y[split - W :]

class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm, self.fc = nn.LSTM(2, 48, batch_first=True), nn.Linear(48, 1)
    def forward(self, x):
        return self.fc(self.lstm(x)[0][:, -1])

m = Net(); opt = torch.optim.Adam(m.parameters(), lr=5e-3)
for step in range(300):
    idx = torch.randint(0, len(X_tr), (128,))
    opt.zero_grad(); nn.functional.mse_loss(m(X_tr[idx]), y_tr[idx]).backward()
    nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()

with torch.no_grad():
    mae = (m(X_te) - y_te).abs().mean().item() * sd[0].item()           # আসল স্কেলে
naive = (X_te[:, -24, 0:1] - y_te).abs().mean().item() * sd[0].item()   # ২৪ ঘণ্টা আগের মান
print(f"LSTM MAE = {mae:.2f} | seasonal-naive MAE = {naive:.2f} (কাল্পনিক একক)")
