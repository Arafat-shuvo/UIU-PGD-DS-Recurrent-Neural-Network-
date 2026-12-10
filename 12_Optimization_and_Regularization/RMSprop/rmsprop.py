"""RMSprop — প্রতিটি প্যারামিটারের গ্রেডিয়েন্টের বর্গের চলমান গড় দিয়ে ভাগ করে step স্বয়ংক্রিয়ভাবে ঠিক করে।
নিয়ম: s = α·s + (1-α)·g²,  p = p - lr · g / (√s + ε)
ধাপ ১: হাতে নিয়মটি লিখে torch.optim-এর সাথে মেলানো। ধাপ ২: একটি GRU-তে ব্যবহার করে ট্রেনিং।
"""
import torch
from torch import nn

torch.manual_seed(0)

# ---------- ধাপ ১: হাতে লেখা আপডেট নিয়ম ----------
target = torch.tensor([1.0, -2.0, 3.0])
p_manual = torch.zeros(3)
p_torch = torch.zeros(3, requires_grad=True)
opt_ref = torch.optim.RMSprop([p_torch], lr=0.1, alpha=0.99, eps=1e-8)
s = torch.zeros(3); alpha, eps = 0.99, 1e-8
lr = 0.1
for t in range(1, 21):
    # (ক) হাতে-লেখা
    g = 2 * (p_manual - target)                     # f(p) = Σ (p - target)² এর গ্রেডিয়েন্ট
    s = alpha * s + (1 - alpha) * g ** 2            # গ্রেডিয়েন্ট-বর্গের চলমান গড়
    p_manual = p_manual - lr * g / (s.sqrt() + eps)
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
opt = torch.optim.RMSprop(m.parameters(), lr=0.1, alpha=0.99, eps=1e-8)
for epoch in range(100):
    opt.zero_grad()
    loss = nn.functional.cross_entropy(m(x[:800]), y[:800])
    loss.backward()
    nn.utils.clip_grad_norm_(m.parameters(), 1.0)
    opt.step()
acc = (m(x[800:]).argmax(1) == y[800:]).float().mean().item()
print(f"ট্রেনিং শেষে loss={loss.item():.3f}, test acc={acc:.3f}")
