"""RNN-এর চার ধরনের গঠন: one-to-one, one-to-many, many-to-one, many-to-many।
প্রতিটির ইনপুট/আউটপুট shape দেখানো হয়েছে।
"""
import torch
from torch import nn

torch.manual_seed(0)
B, T, I, H = 4, 6, 3, 8
rnn = nn.RNN(I, H, batch_first=True)
x = torch.randn(B, T, I)

# many-to-one: পুরো সিকোয়েন্স পড়ে একটাই আউটপুট (যেমন sentiment)
_, h_last = rnn(x)
many_to_one = nn.Linear(H, 2)(h_last[-1])
print("many-to-one  :", tuple(many_to_one.shape))   # (B, 2)

# many-to-many (সমান দৈর্ঘ্য): প্রতি ধাপে আউটপুট (যেমন POS tagging)
out, _ = rnn(x)
many_to_many = nn.Linear(H, 5)(out)
print("many-to-many :", tuple(many_to_many.shape))  # (B, T, 5)

# one-to-many: একটা ইনপুট থেকে সিকোয়েন্স তৈরি (যেমন image captioning)
cell = nn.RNNCell(I, H)
head = nn.Linear(H, I)
inp = torch.randn(B, I)       # শুধু একটা শুরুর ইনপুট
h = torch.zeros(B, H)
generated = []
for _ in range(T):
    h = cell(inp, h)
    inp = head(h)             # আগের আউটপুটই পরের ইনপুট
    generated.append(inp)
print("one-to-many  :", tuple(torch.stack(generated, 1).shape))  # (B, T, I)

# one-to-one: সাধারণ নিউরাল নেট (কোনো সময়ের ধারণা নেই)
print("one-to-one   :", tuple(nn.Linear(I, 2)(torch.randn(B, I)).shape))
