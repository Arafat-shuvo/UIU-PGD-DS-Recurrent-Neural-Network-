"""GRU পরীক্ষা: RNN / GRU / LSTM — একই কাজ, একই ডেটা, প্যারামিটার ও accuracy তুলনা।"""
import torch
from torch import nn

torch.manual_seed(0)
x = torch.randn(2000, 20, 2)
y = (x[:, :, 0].cumsum(1)[:, -1] > 0).long()     # প্রথম ফিচারের মোট যোগফল > 0 ?
x_tr, y_tr, x_te, y_te = x[:1600], y[:1600], x[1600:], y[1600:]

def last_hidden(out):                     # LSTM-এ (h, c) আসে, বাকিগুলোতে শুধু h
    h = out[1]
    return (h[0] if isinstance(h, tuple) else h)[-1]

for name, layer in [("RNN", nn.RNN), ("GRU", nn.GRU), ("LSTM", nn.LSTM)]:
    torch.manual_seed(0)
    rnn, fc = layer(2, 24, batch_first=True), nn.Linear(24, 2)
    params = list(rnn.parameters()) + list(fc.parameters())
    opt = torch.optim.Adam(params, lr=1e-2)
    for _ in range(150):
        opt.zero_grad()
        nn.functional.cross_entropy(fc(last_hidden(rnn(x_tr))), y_tr).backward()
        opt.step()
    acc = (fc(last_hidden(rnn(x_te))).argmax(1) == y_te).float().mean().item()
    print(f"{name:5s} params={sum(p.numel() for p in params):5d}  test_acc={acc:.3f}")
