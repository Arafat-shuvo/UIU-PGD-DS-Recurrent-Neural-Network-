"""প্রজেক্ট: Weather Forecasting (কৃত্রিম ডেটা) — তাপমাত্রা, আর্দ্রতা, চাপ থেকে পরবর্তী ৬ ঘণ্টার তাপমাত্রা।
মডেল: GRU Encoder → Linear (একসাথে ৬ ধাপ)। আসল ডেটার ক্ষেত্রে CSV লোড করে data টেনসর বদলালেই চলবে।
"""
import math
import torch
from torch import nn

torch.manual_seed(0)
N = 24 * 120
h = torch.arange(N, dtype=torch.float32)
temp = 25 + 6 * torch.sin(2 * math.pi * (h - 8) / 24) + torch.randn(N) * 0.5
humid = 70 - 1.5 * (temp - 25) + torch.randn(N) * 2                      # তাপমাত্রা বাড়লে আর্দ্রতা কমে
press = 1010 + 3 * torch.sin(2 * math.pi * h / (24 * 3)) + torch.randn(N) * 0.3
data = torch.stack([temp, humid, press], 1)

split = int(N * 0.8)
mu, sd = data[:split].mean(0), data[:split].std(0)
z = (data - mu) / sd

W, HZ = 24, 6
n = N - W - HZ + 1
X = torch.stack([z[i : i + W] for i in range(n)])
y = torch.stack([z[i + W : i + W + HZ, 0] for i in range(n)])             # শুধু তাপমাত্রা
X_tr, y_tr, X_te, y_te = X[: split - W], y[: split - W], X[split - W :], y[split - W :]

class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.gru, self.fc = nn.GRU(3, 48, batch_first=True), nn.Linear(48, HZ)
    def forward(self, x):
        return self.fc(self.gru(x)[1][-1])

m = Net(); opt = torch.optim.Adam(m.parameters(), lr=5e-3)
for step in range(300):
    idx = torch.randint(0, len(X_tr), (128,))
    opt.zero_grad(); nn.functional.mse_loss(m(X_tr[idx]), y_tr[idx]).backward(); opt.step()

with torch.no_grad():
    err = (m(X_te) - y_te).abs().mean(0) * sd[0].item()                   # প্রতি ঘণ্টার MAE (°C)
persist = (X_te[:, -1, 0:1] - y_te).abs().mean().item() * sd[0].item()    # "এখনকার মানই থাকবে" বেসলাইন
print("প্রতি ভবিষ্যৎ-ঘণ্টার MAE (°C):", [round(e, 2) for e in err.tolist()])
print(f"persistence বেসলাইন MAE = {persist:.2f} °C")
