"""LSTM — PyTorch ক্লাসিফায়ার + ট্রেনিং। কাজ: সিকোয়েন্সের একদম প্রথম মান (সিগন্যাল) মনে রেখে শেষে বলা,
মাঝে শুধু noise — এটি দীর্ঘ-স্মৃতির পরীক্ষা।
"""
import torch
from torch import nn

torch.manual_seed(0)
T = 30
def make(n):
    sig = torch.randint(0, 2, (n,))                 # মনে রাখার মান (০/১)
    x = torch.randn(n, T, 1) * 0.1                  # noise
    x[:, 0, 0] = sig.float() * 2 - 1                # প্রথম ধাপে সিগন্যাল
    return x, sig

x_tr, y_tr = make(1500); x_te, y_te = make(500)

class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(1, 16, batch_first=True)
        self.fc = nn.Linear(16, 2)
    def forward(self, x):
        _, (h, _) = self.lstm(x)
        return self.fc(h[-1])

model = Net()
# ট্রিক: forget gate-এর bias = 1 দিলে শুরুতেই স্মৃতি ধরে রাখা সহজ হয় (ক্রম: i,f,g,o)
with torch.no_grad():
    model.lstm.bias_ih_l0[16:32].fill_(1.0)
opt = torch.optim.Adam(model.parameters(), lr=1e-2)
for epoch in range(200):
    opt.zero_grad()
    loss = nn.functional.cross_entropy(model(x_tr), y_tr)
    loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    if epoch % 50 == 49:
        acc = (model(x_te).argmax(1) == y_te).float().mean().item()
        print(f"epoch {epoch+1}  loss={loss.item():.3f}  test_acc={acc:.3f}")
