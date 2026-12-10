"""SRU (Simple Recurrent Unit) — ভারী matrix-গুণ সব ধাপে আগেই একসাথে করা যায়;
recurrence শুধু উপাদান-ভিত্তিক (element-wise) তাই দ্রুত।
x~ = W x,  f = σ(W_f x + b_f),  r = σ(W_r x + b_r)
c_t = f ⊙ c_(t-1) + (1-f) ⊙ x~,   h_t = r ⊙ tanh(c_t) + (1-r) ⊙ x   (highway সংযোগ)
"""
import torch
from torch import nn

class SRU(nn.Module):
    def __init__(self, size):                   # ইনপুট ও hidden সমান আকার (highway-র জন্য)
        super().__init__()
        self.lin = nn.Linear(size, 3 * size)
        self.size = size
    def forward(self, x):                       # x: (B, T, size)
        xt, f, r = self.lin(x).chunk(3, dim=-1)  # সব ধাপের জন্য একবারেই (সমান্তরাল)
        f, r = torch.sigmoid(f), torch.sigmoid(r)
        c = x.new_zeros(x.size(0), self.size)
        hs = []
        for t in range(x.size(1)):              # শুধু হালকা element-wise লুপ
            c = f[:, t] * c + (1 - f[:, t]) * xt[:, t]
            hs.append(r[:, t] * torch.tanh(c) + (1 - r[:, t]) * x[:, t])
        return torch.stack(hs, 1)

torch.manual_seed(0)
inp, sru, fc = nn.Linear(2, 16), SRU(16), nn.Linear(16, 2)
x = torch.randn(1500, 20, 2)
y = (x[:, :, 0].sum(1) > 0).long()
params = list(inp.parameters()) + list(sru.parameters()) + list(fc.parameters())
opt = torch.optim.Adam(params, lr=1e-2)
for _ in range(100):
    opt.zero_grad()
    nn.functional.cross_entropy(fc(sru(inp(x[:1200]))[:, -1]), y[:1200]).backward()
    opt.step()
print("SRU test_acc:", (fc(sru(inp(x[1200:]))[:, -1]).argmax(1) == y[1200:]).float().mean().item())
