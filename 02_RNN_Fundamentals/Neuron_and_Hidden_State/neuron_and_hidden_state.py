"""Neuron ও Hidden State — হিডেন স্টেট হলো নেটওয়ার্কের 'স্মৃতি'।
এখানে দেখি: একই শেষ ইনপুট, কিন্তু আগের ইতিহাস আলাদা হলে হিডেন স্টেটও আলাদা।
"""
import torch
from torch import nn

torch.manual_seed(1)
rnn = nn.RNN(1, 4, batch_first=True)

# দুটি সিকোয়েন্স: শেষ মান একই (0.5), কিন্তু শুরুটা আলাদা
a = torch.tensor([[[1.0], [1.0], [0.5]]])
b = torch.tensor([[[-1.0], [-1.0], [0.5]]])

_, ha = rnn(a)
_, hb = rnn(b)
print("a-এর শেষ hidden:", ha.flatten().detach().numpy().round(3))
print("b-এর শেষ hidden:", hb.flatten().detach().numpy().round(3))
print("পার্থক্য আছে? ->", not torch.allclose(ha, hb))  # True মানে স্মৃতি কাজ করছে

# প্রতিটি ধাপে hidden কীভাবে বদলায়
out, _ = rnn(a)
for t in range(out.shape[1]):
    print(f"ধাপ {t}: {out[0, t].detach().numpy().round(3)}")
