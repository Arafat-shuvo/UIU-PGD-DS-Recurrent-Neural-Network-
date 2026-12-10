"""LSTM একদম শুরু থেকে — nn.LSTM ছাড়া হাতে লেখা সেল, PyTorch-এর ফলের সাথে মিলিয়ে দেখা।"""
import torch
from torch import nn

torch.manual_seed(0)
B, T, I, H = 2, 6, 3, 4
x = torch.randn(B, T, I)
ref = nn.LSTM(I, H, batch_first=True)
ref_out, (ref_h, ref_c) = ref(x)

# একই weight হাতে লেখা সেলে ব্যবহার
W_ih, W_hh = ref.weight_ih_l0, ref.weight_hh_l0
b = ref.bias_ih_l0 + ref.bias_hh_l0

def lstm_step(x_t, h, c):
    gates = x_t @ W_ih.T + h @ W_hh.T + b
    i, f, g, o = gates.chunk(4, dim=1)                  # input, forget, candidate, output
    i, f, g, o = torch.sigmoid(i), torch.sigmoid(f), torch.tanh(g), torch.sigmoid(o)
    c = f * c + i * g                                   # cell state আপডেট
    h = o * torch.tanh(c)                               # hidden state
    return h, c

h = torch.zeros(B, H); c = torch.zeros(B, H)
outs = []
for t in range(T):
    h, c = lstm_step(x[:, t], h, c)
    outs.append(h)
out = torch.stack(outs, 1)
print("hidden মেলে?", torch.allclose(out, ref_out, atol=1e-5))
print("cell মেলে?  ", torch.allclose(c, ref_c[0], atol=1e-5))
