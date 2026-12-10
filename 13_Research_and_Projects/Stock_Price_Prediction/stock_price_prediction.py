"""প্রজেক্ট: Stock Price Prediction (কৃত্রিম দাম — random walk + সামান্য ট্রেন্ড)।
সতর্কতা: আসল শেয়ারবাজার প্রায় অনির্দেশ্য; এই কোড শিক্ষামূলক, বিনিয়োগ-পরামর্শ নয়।
ভালো নিয়ম: দাম নয়, *রিটার্ন* অনুমান করা; temporal split; naive বেসলাইনের সাথে তুলনা।
"""
import torch
from torch import nn

torch.manual_seed(0)
N = 2000
ret = 0.0005 + 0.01 * torch.randn(N)                     # দৈনিক রিটার্ন (শুধু noise + সামান্য drift)
price = 100 * torch.exp(ret.cumsum(0))                   # দাম = রিটার্নের গুণফল

split = 1600
mu, sd = ret[:split].mean(), ret[:split].std()           # শুধু train থেকে
z = ((ret - mu) / sd).unsqueeze(1)

W = 20
X = torch.stack([z[i : i + W] for i in range(N - W)]); y = z[W:]
X_tr, y_tr, X_te, y_te = X[: split - W], y[: split - W], X[split - W :], y[split - W :]

class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm, self.fc = nn.LSTM(1, 32, batch_first=True), nn.Linear(32, 1)
    def forward(self, x):
        return self.fc(self.lstm(x)[0][:, -1])

m = Net(); opt = torch.optim.Adam(m.parameters(), lr=3e-3, weight_decay=1e-4)
for _ in range(150):
    opt.zero_grad(); nn.functional.mse_loss(m(X_tr), y_tr).backward(); opt.step()

with torch.no_grad():
    pred = m(X_te)
mse_model = nn.functional.mse_loss(pred, y_te).item()
mse_zero = nn.functional.mse_loss(torch.zeros_like(y_te), y_te).item()   # "রিটার্ন = গড়" বেসলাইন
dir_acc = ((pred.sign() == y_te.sign()).float().mean()).item()
print(f"মডেল MSE = {mse_model:.3f} | বেসলাইন MSE = {mse_zero:.3f}")
print(f"দিক (up/down) accuracy = {dir_acc:.3f}  (≈0.50 মানে এলোমেলো অনুমানের সমান)")
