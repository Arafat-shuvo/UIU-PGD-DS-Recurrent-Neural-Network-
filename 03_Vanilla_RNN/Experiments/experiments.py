"""Vanilla RNN পরীক্ষা: hidden width ৩২/৬৪/১২৮ — একই ডেটা-স্প্লিটে তুলনা।
রিপোর্ট: প্যারামিটার সংখ্যা, সময়, validation accuracy।
"""
import time
import torch
from torch import nn

def make_data(n, T=15, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, T, 4, generator=g)
    y = (x[:, :, 0].sum(1) > x[:, :, 1].sum(1)).long()  # দুই ফিচারের যোগফল তুলনা
    return x, y

x_tr, y_tr = make_data(2000, seed=1)
x_va, y_va = make_data(500, seed=2)   # সব মডেলের জন্য একই validation

for hidden in (32, 64, 128):
    torch.manual_seed(0)
    rnn, fc = nn.RNN(4, hidden, batch_first=True), nn.Linear(hidden, 2)
    params = list(rnn.parameters()) + list(fc.parameters())
    opt = torch.optim.Adam(params, lr=5e-3)
    start = time.time()
    for _ in range(100):
        opt.zero_grad()
        loss = nn.functional.cross_entropy(fc(rnn(x_tr)[1][-1]), y_tr)
        loss.backward()
        nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
    with torch.no_grad():
        acc = (fc(rnn(x_va)[1][-1]).argmax(1) == y_va).float().mean().item()
    n_params = sum(p.numel() for p in params)
    print(f"hidden={hidden:3d} | params={n_params:6d} | সময়={time.time()-start:.1f}s | val_acc={acc:.3f}")
