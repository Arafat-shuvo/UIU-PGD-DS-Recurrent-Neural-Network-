"""LSTM পরীক্ষা: Vanilla RNN বনাম LSTM — সিগন্যাল মনে রাখার দূরত্ব (T) বাড়ালে কী হয়।"""
import torch
from torch import nn

def make(n, T, seed):
    g = torch.Generator().manual_seed(seed)
    sig = torch.randint(0, 2, (n,), generator=g)
    x = torch.randn(n, T, 1, generator=g) * 0.5
    x[:, 0, 0] = sig.float() * 2 - 1
    return x, sig

def run(kind, T):
    torch.manual_seed(0)
    x_tr, y_tr = make(1000, T, 1); x_te, y_te = make(500, T, 2)
    rnn = (nn.LSTM if kind == "LSTM" else nn.RNN)(1, 16, batch_first=True)
    fc = nn.Linear(16, 2)
    if kind == "LSTM":  # forget gate bias = 1 (ক্রম: i,f,g,o)
        with torch.no_grad():
            rnn.bias_ih_l0[16:32].fill_(1.0)
    params = list(rnn.parameters()) + list(fc.parameters())
    opt = torch.optim.Adam(params, lr=1e-2)
    for _ in range(200):
        opt.zero_grad()
        out = rnn(x_tr)[1]
        h = out[0][-1] if kind == "LSTM" else out[-1]
        nn.functional.cross_entropy(fc(h), y_tr).backward()
        nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
    out = rnn(x_te)[1]
    h = out[0][-1] if kind == "LSTM" else out[-1]
    return (fc(h).argmax(1) == y_te).float().mean().item()

for T in (10, 30, 60):
    print(f"T={T:3d} | RNN acc={run('RNN', T):.2f} | LSTM acc={run('LSTM', T):.2f}")
