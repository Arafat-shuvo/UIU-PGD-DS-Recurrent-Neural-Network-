"""GRU একদম শুরু থেকে — হাতে লেখা সেল, nn.GRU-র সাথে মিলিয়ে দেখা।"""
import torch
from torch import nn

torch.manual_seed(0)
B, T, I, H = 2, 6, 3, 4
x = torch.randn(B, T, I)
ref = nn.GRU(I, H, batch_first=True)
ref_out, ref_h = ref(x)

W_ih, W_hh = ref.weight_ih_l0, ref.weight_hh_l0
b_ih, b_hh = ref.bias_ih_l0, ref.bias_hh_l0

def gru_step(x_t, h):
    i_r, i_z, i_n = (x_t @ W_ih.T + b_ih).chunk(3, dim=1)
    h_r, h_z, h_n = (h @ W_hh.T + b_hh).chunk(3, dim=1)
    r = torch.sigmoid(i_r + h_r)            # reset gate
    z = torch.sigmoid(i_z + h_z)            # update gate
    n = torch.tanh(i_n + r * h_n)           # candidate
    return (1 - z) * n + z * h              # নতুন hidden

h = torch.zeros(B, H)
outs = []
for t in range(T):
    h = gru_step(x[:, t], h)
    outs.append(h)
print("hidden মেলে?", torch.allclose(torch.stack(outs, 1), ref_out, atol=1e-5))
