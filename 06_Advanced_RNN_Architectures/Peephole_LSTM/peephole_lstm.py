"""Peephole LSTM — গেটগুলো cell state-কেও 'উঁকি' দিয়ে দেখতে পায়।
i = σ(W_i x + U_i h + p_i ⊙ c_(t-1)),  f = σ(W_f x + U_f h + p_f ⊙ c_(t-1))
c = f ⊙ c_(t-1) + i ⊙ tanh(W_g x + U_g h),  o = σ(W_o x + U_o h + p_o ⊙ c_t)
"""
import torch
from torch import nn

class PeepholeLSTMCell(nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.ih = nn.Linear(input_size, 4 * hidden_size)
        self.hh = nn.Linear(hidden_size, 4 * hidden_size, bias=False)
        self.p_i = nn.Parameter(torch.zeros(hidden_size))   # peephole weight-গুলো
        self.p_f = nn.Parameter(torch.zeros(hidden_size))
        self.p_o = nn.Parameter(torch.zeros(hidden_size))
    def forward(self, x, state):
        h, c = state
        i, f, g, o = (self.ih(x) + self.hh(h)).chunk(4, dim=1)
        i = torch.sigmoid(i + self.p_i * c)       # input gate cell দেখে
        f = torch.sigmoid(f + self.p_f * c)       # forget gate cell দেখে
        c = f * c + i * torch.tanh(g)
        o = torch.sigmoid(o + self.p_o * c)       # output gate নতুন cell দেখে
        return o * torch.tanh(c), c

torch.manual_seed(0)
cell, fc = PeepholeLSTMCell(1, 16), nn.Linear(16, 2)
T = 20
def make(n):
    sig = torch.randint(0, 2, (n,)); x = torch.randn(n, T, 1) * 0.3
    x[:, 0, 0] = sig.float() * 2 - 1
    return x, sig
x_tr, y_tr = make(1200); x_te, y_te = make(400)

def forward(x):
    h = c = x.new_zeros(x.size(0), 16)
    for t in range(x.size(1)):
        h, c = cell(x[:, t], (h, c))
    return fc(h)

params = list(cell.parameters()) + list(fc.parameters())
opt = torch.optim.Adam(params, lr=1e-2)
for _ in range(100):
    opt.zero_grad()
    nn.functional.cross_entropy(forward(x_tr), y_tr).backward()
    nn.utils.clip_grad_norm_(params, 1.0)
    opt.step()
print("Peephole LSTM test_acc:", (forward(x_te).argmax(1) == y_te).float().mean().item())
