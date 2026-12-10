"""Candidate Cell State — নতুন প্রার্থী স্মৃতি g_t = tanh(W_g [x_t, h_(t-1)] + b_g)।
মান -১ থেকে +১; input gate ঠিক করে এর কতটুকু লেখা হবে।
"""
import torch
from torch import nn

torch.manual_seed(0)
I, H, B = 3, 4, 2
cell = nn.LSTMCell(I, H)            # PyTorch-এর LSTM সেল (weight এখান থেকে নেব)
x = torch.randn(B, I)               # বর্তমান ইনপুট x_t
h_prev = torch.randn(B, H)          # আগের hidden state
c_prev = torch.randn(B, H)          # আগের cell state

# চারটি গেটের কাঁচা মান একসাথে: ক্রম = [input, forget, candidate, output]
gates = x @ cell.weight_ih.T + cell.bias_ih + h_prev @ cell.weight_hh.T + cell.bias_hh
i_raw, f_raw, g_raw, o_raw = gates.chunk(4, dim=1)

g = torch.tanh(g_raw)
print("candidate g:\n", g.detach().numpy().round(3))
print("সীমা ঠিক আছে (-1..1)?", bool((g.abs() <= 1).all()))
i = torch.sigmoid(i_raw)
print("c_new (f=0 ধরে, শুধু নতুন তথ্য) = i*g:\n", (i * g).detach().numpy().round(3))
