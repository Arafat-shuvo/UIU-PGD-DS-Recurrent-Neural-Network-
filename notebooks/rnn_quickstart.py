"""দ্রুত শুরু (Quickstart) — পুরো রিপো সবচেয়ে সংক্ষিপ্ত উদাহরণ: RNN / LSTM / GRU একই কাজে।
Jupyter-এ ব্যবহার করতে প্রতিটি `# %%` অংশ আলাদা সেল হিসেবে কপি করুন (VS Code-এ `# %%` সরাসরি সেল)।
"""
# %% ১) ইমপোর্ট ও seed
import torch
from torch import nn
torch.manual_seed(0)

# %% ২) ডেটা: সিকোয়েন্সের যোগফল ধনাত্মক কিনা
x = torch.randn(1000, 20, 1)
y = (x.sum((1, 2)) > 0).long()

# %% ৩) তিনটি মডেল একই কাঠামোয়
def build(kind):
    rnn = getattr(nn, kind)(1, 16, batch_first=True)
    return rnn, nn.Linear(16, 2)

def last_hidden(out):
    h = out[1]
    return (h[0] if isinstance(h, tuple) else h)[-1]       # LSTM-এ (h, c) থেকে h

# %% ৪) ট্রেনিং ও ফল
for kind in ("RNN", "LSTM", "GRU"):
    torch.manual_seed(0)
    rnn, fc = build(kind)
    params = list(rnn.parameters()) + list(fc.parameters())
    opt = torch.optim.Adam(params, lr=1e-2)
    for _ in range(100):
        opt.zero_grad()
        nn.functional.cross_entropy(fc(last_hidden(rnn(x[:800]))), y[:800]).backward()
        opt.step()
    acc = (fc(last_hidden(rnn(x[800:]))).argmax(1) == y[800:]).float().mean().item()
    print(f"{kind:5s} test accuracy = {acc:.3f}")
