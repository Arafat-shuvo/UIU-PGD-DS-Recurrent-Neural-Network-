"""SGD (momentum সহ) — সবচেয়ে সরল optimizer।
নিয়ম: v = μ·v + g,  p = p - lr·v   (μ = momentum, এখানে 0.9)
ধাপ ১: হাতে নিয়মটি লিখে torch.optim-এর সাথে মেলানো। ধাপ ২: একটি GRU-তে ব্যবহার করে ট্রেনিং।
"""
import torch
from torch import nn

torch.manual_seed(0)

# ---------- ধাপ ১: হাতে লেখা আপডেট নিয়ম ----------
target = torch.tensor([1.0, -2.0, 3.0])
p_manual = torch.zeros(3)
p_torch = torch.zeros(3, requires_grad=True)
opt_ref = torch.optim.SGD([p_torch], lr=0.01, momentum=0.9)
v = torch.zeros(3)                                 # velocity-র শুরু
lr = 0.01
for t in range(1, 21):
    # (ক) হাতে-লেখা
    g = 2 * (p_manual - target)                     # f(p) = Σ (p - target)² এর গ্রেডিয়েন্ট
    v = 0.9 * v + g                                 # velocity: আগের দিকের স্মৃতি
    p_manual = p_manual - lr * v
    # (খ) torch.optim
    opt_ref.zero_grad()
    ((p_torch - target) ** 2).sum().backward()
    opt_ref.step()
print("হাতে-লেখা == torch.optim ?", torch.allclose(p_manual, p_torch.detach(), atol=1e-5))

# ---------- ধাপ ২: আসল মডেলে ----------
x = torch.randn(1000, 15, 2)
y = (x[:, :, 0].sum(1) > 0).long()
class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.gru, self.fc = nn.GRU(2, 24, batch_first=True), nn.Linear(24, 2)
    def forward(self, x):
        return self.fc(self.gru(x)[1][-1])
m = Net()
opt = torch.optim.SGD(m.parameters(), lr=0.05, momentum=0.9)
for epoch in range(100):
    opt.zero_grad()
    loss = nn.functional.cross_entropy(m(x[:800]), y[:800])
    loss.backward()
    nn.utils.clip_grad_norm_(m.parameters(), 1.0)
    opt.step()
acc = (m(x[800:]).argmax(1) == y[800:]).float().mean().item()
print(f"ট্রেনিং শেষে loss={loss.item():.3f}, test acc={acc:.3f}")
