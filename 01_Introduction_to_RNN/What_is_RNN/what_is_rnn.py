"""RNN কী? — নিজে হাতে একটা RNN সেল বানিয়ে PyTorch-এর nn.RNN-এর সাথে মিলিয়ে দেখা।

মূল সূত্র:  h_t = tanh(x_t @ W_xh + h_(t-1) @ W_hh + b)
"""
import torch
from torch import nn

torch.manual_seed(0)  # প্রতিবার একই ফল পাওয়ার জন্য seed

# ধাপ ১: ডেটার আকার ঠিক করি
batch, seq_len, input_size, hidden_size = 2, 5, 3, 4
x = torch.randn(batch, seq_len, input_size)  # (ব্যাচ, সময়-ধাপ, ফিচার)

# ধাপ ২: PyTorch-এর নিজস্ব RNN
rnn = nn.RNN(input_size, hidden_size, batch_first=True)  # ডিফল্ট activation = tanh
out_torch, h_torch = rnn(x)  # out: সব ধাপের hidden, h: শেষ ধাপের hidden

# ধাপ ৩: একই weight নিয়ে নিজে হাতে লুপ চালাই
W_xh = rnn.weight_ih_l0.T   # (input, hidden)
W_hh = rnn.weight_hh_l0.T   # (hidden, hidden)
b = rnn.bias_ih_l0 + rnn.bias_hh_l0

h = torch.zeros(batch, hidden_size)  # শুরুর hidden state h0 = 0
outputs = []
for t in range(seq_len):                       # প্রতিটি সময়-ধাপে একবার
    h = torch.tanh(x[:, t] @ W_xh + h @ W_hh + b)  # আগের h আর নতুন x মিশিয়ে নতুন h
    outputs.append(h)
out_manual = torch.stack(outputs, dim=1)       # (ব্যাচ, সময়, hidden)

# ধাপ ৪: দুটো ফল মেলে কিনা যাচাই
print("আউটপুট shape:", tuple(out_manual.shape))
print("হাতে-লেখা RNN == nn.RNN ?", torch.allclose(out_manual, out_torch, atol=1e-6))
