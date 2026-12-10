"""Cell State বনাম Hidden State।
cell state c_t = দীর্ঘমেয়াদি স্মৃতি (গেট দিয়ে নিয়ন্ত্রিত যোগ/গুণ),
hidden state h_t = স্বল্পমেয়াদি আউটপুট = o_t * tanh(c_t)।
"""
import torch
from torch import nn

torch.manual_seed(0)
lstm = nn.LSTM(input_size=2, hidden_size=3, batch_first=True)
x = torch.randn(1, 6, 2)

# শুরু থেকে এক ধাপ করে চালিয়ে দুই স্টেটের পরিবর্তন দেখি
h = torch.zeros(1, 1, 3)
c = torch.zeros(1, 1, 3)
for t in range(x.shape[1]):
    _, (h, c) = lstm(x[:, t : t + 1], (h, c))   # স্টেট পরের ধাপে পাঠাই
    print(f"t={t}  h={h.flatten().detach().numpy().round(3)}  c={c.flatten().detach().numpy().round(3)}")

# |h| ≤ 1 সবসময় (tanh*sigmoid), কিন্তু c যেকোনো মান হতে পারে
print("সর্বোচ্চ |h|:", h.abs().max().item())
