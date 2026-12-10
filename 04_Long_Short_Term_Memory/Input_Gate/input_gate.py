"""Input Gate — নতুন তথ্যের কতটুকু cell state-এ লিখব।
সূত্র: i_t = sigmoid(W_i [x_t, h_(t-1)] + b_i)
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

i = torch.sigmoid(i_raw)            # ০–১ এর মধ্যে
g = torch.tanh(g_raw)               # নতুন প্রার্থী তথ্য (candidate)
print("input gate মান:\n", i.detach().numpy().round(3))
print("লেখা হবে i*g:\n", (i * g).detach().numpy().round(3))
