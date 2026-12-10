"""Output Gate — cell state-এর কতটুকু hidden state হিসেবে বাইরে প্রকাশ করব।
সূত্র: o_t = sigmoid(W_o [x_t, h_(t-1)] + b_o),  h_t = o_t * tanh(c_t)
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

f, i, g, o = torch.sigmoid(f_raw), torch.sigmoid(i_raw), torch.tanh(g_raw), torch.sigmoid(o_raw)
c = f * c_prev + i * g              # নতুন cell state
h = o * torch.tanh(c)               # output gate দিয়ে ছেঁকে hidden state
print("output gate মান:\n", o.detach().numpy().round(3))
h_ref, _ = cell(x, (h_prev, c_prev))
print("PyTorch-এর h-এর সাথে মেলে?", torch.allclose(h, h_ref, atol=1e-6))
