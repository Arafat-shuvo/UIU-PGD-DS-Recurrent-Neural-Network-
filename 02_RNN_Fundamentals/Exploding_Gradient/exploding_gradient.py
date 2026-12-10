"""Exploding Gradient — W_hh বড় হলে গ্রেডিয়েন্ট বিস্ফোরিত হয়; সমাধান: gradient clipping।"""
import torch
from torch import nn

torch.manual_seed(0)
T, H = 40, 16
rnn = nn.RNN(1, H, nonlinearity="relu", batch_first=True)  # relu-তে বিস্ফোরণ বেশি দেখা যায়
with torch.no_grad():
    rnn.weight_hh_l0.copy_(torch.eye(H) * 1.5)  # বড় recurrent weight (>1)

x = torch.randn(4, T, 1)
out, _ = rnn(x)
out[:, -1].sum().backward()

norm_before = torch.sqrt(sum(p.grad.pow(2).sum() for p in rnn.parameters()))
print(f"Clipping-এর আগে gradient norm: {norm_before:.2e}")

# সমাধান: গ্রেডিয়েন্টের মোট norm একটা সীমার (১.০) মধ্যে রাখা
nn.utils.clip_grad_norm_(rnn.parameters(), max_norm=1.0)
norm_after = torch.sqrt(sum(p.grad.pow(2).sum() for p in rnn.parameters()))
print(f"Clipping-এর পরে gradient norm: {norm_after:.2f}")
