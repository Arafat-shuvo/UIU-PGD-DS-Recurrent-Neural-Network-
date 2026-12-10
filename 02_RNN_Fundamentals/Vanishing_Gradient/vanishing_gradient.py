"""Vanishing Gradient — পুরনো ধাপের গ্রেডিয়েন্ট কীভাবে ক্ষুদ্র হয়ে যায়।
প্রতিটি ধাপে W_hh-এর (ছোট) গুণ জমে গ্রেডিয়েন্ট ০-র দিকে যায়।
"""
import torch
from torch import nn

torch.manual_seed(0)
T, H = 50, 16
cell = nn.RNNCell(1, H)  # এক ধাপের RNN সেল, যাতে প্রতিটি h আলাদাভাবে ধরা যায়
with torch.no_grad():
    cell.weight_hh.copy_(torch.eye(H) * 0.5)  # ছোট recurrent weight (spectral radius 0.5)

x = torch.randn(1, T, 1)
h = torch.zeros(1, H)
hs = []
for t in range(T):
    h = cell(x[:, t], h)
    h.retain_grad()   # এই h-এর গ্রেডিয়েন্ট পরে দেখব
    hs.append(h)

hs[-1].sum().backward()  # loss শুধু শেষ ধাপের উপর নির্ভর করে

# প্রতিটি ধাপের hidden-এ গ্রেডিয়েন্ট কত?
for t in [0, 10, 20, 30, 40, 49]:
    print(f"ধাপ {t:2d} -এর গ্রেডিয়েন্ট norm = {hs[t].grad.norm().item():.2e}")
print("ফলাফল: শুরুর ধাপের গ্রেডিয়েন্ট প্রায় শূন্য → দীর্ঘ-নির্ভরতা শেখা কঠিন।")
