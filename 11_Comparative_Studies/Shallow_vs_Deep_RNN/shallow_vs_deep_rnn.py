"""অগভীর বনাম গভীর — নিয়ন্ত্রিত তুলনা: একই ডেটা, একই optimizer/lr/epoch, ২টি seed-এর গড়।
কাজ: সিকোয়েন্সের প্রথম ধাপের সংকেত (±১) মনে রেখে শেষে ক্লাস বলা; মাঝে noise।
রিপোর্ট: test accuracy, প্যারামিটার সংখ্যা, প্রশিক্ষণ-সময়।
"""
import time
import torch
from torch import nn

T = 30
def make(n, seed):
    g = torch.Generator().manual_seed(seed)
    sig = torch.randint(0, 2, (n,), generator=g)
    x = torch.randn(n, T, 1, generator=g) * 0.5
    x[:, 0, 0] = sig.float() * 2 - 1                      # প্রথম ধাপে সংকেত
    return x, sig

class Net(nn.Module):
    def __init__(self, kind, layers=1, bidir=False, hidden=24):
        super().__init__()
        self.bidir = bidir
        self.rnn = getattr(nn, kind)(1, hidden, num_layers=layers, batch_first=True, bidirectional=bidir)
        self.fc = nn.Linear(hidden * (2 if bidir else 1), 2)
        if kind == "LSTM":                                # forget gate bias = 1 (ক্রম i,f,g,o)
            with torch.no_grad():
                for name, p in self.rnn.named_parameters():
                    if name.startswith("bias_ih"):
                        p[hidden : 2 * hidden].fill_(1.0)
    def forward(self, x):
        _, h = self.rnn(x)
        h = h[0] if isinstance(h, tuple) else h            # LSTM হলে (h, c) থেকে h
        feat = torch.cat([h[-2], h[-1]], -1) if self.bidir else h[-1]
        return self.fc(feat)

def run(cfg, seed):
    torch.manual_seed(seed)
    x_tr, y_tr = make(600, seed + 100); x_te, y_te = make(400, seed + 200)
    m = Net(**cfg); opt = torch.optim.Adam(m.parameters(), lr=1e-2)
    start = time.time()
    for _ in range(100):
        opt.zero_grad()
        nn.functional.cross_entropy(m(x_tr), y_tr).backward()
        nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
    acc = (m(x_te).argmax(1) == y_te).float().mean().item()
    return acc, sum(p.numel() for p in m.parameters()), time.time() - start

configs = {"RNN 1 layer": dict(kind="RNN", layers=1), "RNN 3 layers": dict(kind="RNN", layers=3), "LSTM 1 layer": dict(kind="LSTM", layers=1), "LSTM 3 layers": dict(kind="LSTM", layers=3)}
print(f"{'মডেল':22s} {'acc(গড়)':>9s} {'params':>8s} {'সময়(s)':>8s}")
for name, cfg in configs.items():
    res = [run(cfg, s) for s in range(2)]                 # ২টি seed
    print(f"{name:22s} {sum(r[0] for r in res)/2:9.3f} {res[0][1]:8d} {sum(r[2] for r in res)/2:8.1f}")
