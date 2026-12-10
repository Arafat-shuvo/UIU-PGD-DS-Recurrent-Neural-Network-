"""Vanilla RNN-এর গণিত, সংখ্যা দিয়ে যাচাই:
১) প্যারামিটার সংখ্যার সূত্র  ২) tanh-এর derivative  ৩) গ্রেডিয়েন্টে W_hh-এর গুণফল
"""
import torch
from torch import nn

I, H = 7, 5
rnn = nn.RNN(I, H)

# ১) প্যারামিটার = H*I (W_xh) + H*H (W_hh) + 2*H (দুটি bias, PyTorch-এ আলাদা)
formula = H * I + H * H + 2 * H
actual = sum(p.numel() for p in rnn.parameters())
print("সূত্র =", formula, "| আসল =", actual, "| মেলে?", formula == actual)

# ২) d tanh(a)/da = 1 - tanh(a)^2
a = torch.linspace(-3, 3, 7, requires_grad=True)
torch.tanh(a).sum().backward()
print("autograd derivative == 1 - tanh^2 ?", torch.allclose(a.grad, 1 - torch.tanh(a).detach() ** 2))

# ৩) dh_T/dh_0 = ∏ (diag(1-h_t^2) · W_hh^T) — ধাপ বাড়লে গুণফল ছোট/বড় হয়
torch.manual_seed(0)
W = torch.randn(H, H) * 0.3
J = torch.eye(H)
for t in range(1, 21):
    J = J @ W.T * 0.8       # 0.8 ≈ গড় tanh-derivative ধরে নিলাম
    if t in (1, 5, 10, 20):
        print(f"T={t:2d} Jacobian norm = {J.norm():.2e}")
