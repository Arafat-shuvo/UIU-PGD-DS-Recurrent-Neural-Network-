"""Forget Gate — আগের cell state-এর কতটুকু ভুলে যাব (০ = সব ভুলি, ১ = সব রাখি)।
সূত্র: f_t = sigmoid(W_f [x_t, h_(t-1)] + b_f)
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

f = torch.sigmoid(f_raw)            # মান ০–১ এর মধ্যে
print("forget gate মান:\n", f.detach().numpy().round(3))

kept = f * c_prev                   # পুরনো স্মৃতির যতটুকু রাখা হলো
print("আগের c_prev:\n", c_prev.detach().numpy().round(3))
print("রাখা অংশ f*c_prev:\n", kept.detach().numpy().round(3))
