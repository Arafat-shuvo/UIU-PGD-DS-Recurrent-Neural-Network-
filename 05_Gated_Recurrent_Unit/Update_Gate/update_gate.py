"""Update Gate — পুরনো hidden রাখব, না নতুন candidate নেব, তার ভারসাম্য।
সূত্র: z_t = sigmoid(W_z x_t + U_z h_(t-1) + b_z),  h_t = (1 - z_t) * n_t + z_t * h_(t-1)
"""
import torch
from torch import nn

torch.manual_seed(0)
I, H, B = 3, 4, 2
cell = nn.GRUCell(I, H)             # PyTorch-এর GRU সেল (weight এখান থেকে নেব)
x = torch.randn(B, I)               # বর্তমান ইনপুট
h_prev = torch.randn(B, H)          # আগের hidden state

# GRU-তে weight-এর ক্রম: [reset, update, new]
gi = x @ cell.weight_ih.T + cell.bias_ih
gh = h_prev @ cell.weight_hh.T + cell.bias_hh
i_r, i_z, i_n = gi.chunk(3, dim=1)
h_r, h_z, h_n = gh.chunk(3, dim=1)

z = torch.sigmoid(i_z + h_z)              # update gate (০–১)
r = torch.sigmoid(i_r + h_r)
n = torch.tanh(i_n + r * h_n)
h_new = (1 - z) * n + z * h_prev          # z বড় → পুরনো স্মৃতি বেশি রাখি
print("update gate:\n", z.detach().numpy().round(3))
print("PyTorch-এর সাথে মেলে?", torch.allclose(h_new, cell(x, h_prev), atol=1e-6))
