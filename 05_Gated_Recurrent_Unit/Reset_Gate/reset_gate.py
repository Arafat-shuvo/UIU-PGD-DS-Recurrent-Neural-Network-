"""Reset Gate — আগের hidden state-এর কতটুকু নতুন প্রার্থী (candidate) বানাতে কাজে লাগবে।
সূত্র: r_t = sigmoid(W_r x_t + U_r h_(t-1) + b_r),  n_t = tanh(W_n x_t + r_t * (U_n h_(t-1)) + b_n)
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

r = torch.sigmoid(i_r + h_r)              # reset gate (০–১)
n = torch.tanh(i_n + r * h_n)             # candidate: r কম হলে অতীত প্রায় উপেক্ষিত
print("reset gate:\n", r.detach().numpy().round(3))
print("candidate n:\n", n.detach().numpy().round(3))
n_no_past = torch.tanh(i_n)               # r = 0 হলে শুধু বর্তমান ইনপুট থেকে
print("r=0 হলে candidate (অতীত ছাড়া):\n", n_no_past.detach().numpy().round(3))
