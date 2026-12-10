"""Adam — momentum (প্রথম moment) + RMSprop (দ্বিতীয় moment) + bias correction।
নিয়ম: m = β₁m+(1-β₁)g,  v = β₂v+(1-β₂)g²,  m̂ = m/(1-β₁ᵗ),  v̂ = v/(1-β₂ᵗ),  p = p - lr·m̂/(√v̂+ε)
ধাপ ১: হাতে নিয়মটি লিখে torch.optim-এর সাথে মেলানো। ধাপ ২: একটি GRU-তে ব্যবহার করে ট্রেনিং।
"""
import torch
from torch import nn

torch.manual_seed(0)

# ---------- ধাপ ১: হাতে লেখা আপডেট নিয়ম ----------
target = torch.tensor([1.0, -2.0, 3.0])
p_manual = torch.zeros(3)
p_torch = torch.zeros(3, requires_grad=True)
opt_ref = torch.optim.Adam([p_torch], lr=0.1, betas=(0.9, 0.999), eps=1e-8)
m = torch.zeros(3); v = torch.zeros(3); b1, b2, eps = 0.9, 0.999, 1e-8
lr = 0.1
for t in range(1, 21):
    # (ক) হাতে-লেখা
    g = 2 * (p_manual - target)                     # f(p) = Σ (p - target)² এর গ্রেডিয়েন্ট
    m = b1 * m + (1 - b1) * g                       # প্রথম moment (গড় দিক)
    v = b2 * v + (1 - b2) * g ** 2                  # দ্বিতীয় moment (গড় বর্গ)
    m_hat, v_hat = m / (1 - b1 ** t), v / (1 - b2 ** t)   # শুরুর দিকের পক্ষপাত সংশোধন
    p_manual = p_manual - lr * m_hat / (v_hat.sqrt() + eps)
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
opt = torch.optim.Adam(m.parameters(), lr=0.1, betas=(0.9, 0.999), eps=1e-8)
for epoch in range(100):
    opt.zero_grad()
    loss = nn.functional.cross_entropy(m(x[:800]), y[:800])
    loss.backward()
    nn.utils.clip_grad_norm_(m.parameters(), 1.0)
    opt.step()
acc = (m(x[800:]).argmax(1) == y[800:]).float().mean().item()
print(f"ট্রেনিং শেষে loss={loss.item():.3f}, test acc={acc:.3f}")
