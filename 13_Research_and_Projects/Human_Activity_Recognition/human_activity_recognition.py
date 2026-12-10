"""প্রজেক্ট: Human Activity Recognition (কৃত্রিম accelerometer ডেটা, ৩ অক্ষ)।
৩টি কার্যকলাপ: ০ = বসে থাকা (প্রায় স্থির), ১ = হাঁটা (ধীর কম্পন), ২ = দৌড়ানো (দ্রুত ও বড় কম্পন)।
আসল ডেটা (UCI HAR) দিলে একই GRU পাইপলাইন ব্যবহার করা যাবে।
"""
import math
import torch
from torch import nn

torch.manual_seed(0)
T = 100
def make(n):
    y = torch.randint(0, 3, (n,))
    freq = torch.tensor([0.0, 0.1, 0.3])[y].view(n, 1, 1)         # কার্যকলাপভেদে কম্পনের হার
    amp = torch.tensor([0.05, 1.0, 2.0])[y].view(n, 1, 1)
    t = torch.arange(T).float().view(1, T, 1)
    phase = torch.rand(n, 1, 3) * 2 * math.pi                     # প্রতি অক্ষে আলাদা ফেজ
    x = amp * torch.sin(2 * math.pi * freq * t + phase) + 0.2 * torch.randn(n, T, 3)
    return x, y

x_tr, y_tr = make(1200); x_te, y_te = make(300)
mu, sd = x_tr.mean((0, 1)), x_tr.std((0, 1))                      # অক্ষভিত্তিক scaler (train থেকে)
x_tr, x_te = (x_tr - mu) / sd, (x_te - mu) / sd

class HAR(nn.Module):
    def __init__(self):
        super().__init__()
        self.gru, self.fc = nn.GRU(3, 32, batch_first=True), nn.Linear(32, 3)
    def forward(self, x):
        return self.fc(self.gru(x)[1][-1])

m = HAR(); opt = torch.optim.Adam(m.parameters(), lr=1e-2)
for epoch in range(60):
    opt.zero_grad(); nn.functional.cross_entropy(m(x_tr), y_tr).backward()
    nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
with torch.no_grad():
    pred = m(x_te).argmax(1)
print("test accuracy:", (pred == y_te).float().mean().item())
for c, name in enumerate(["বসা", "হাঁটা", "দৌড়ানো"]):
    mask = y_te == c
    print(f"  {name}: {(pred[mask] == c).float().mean().item():.2f}")
