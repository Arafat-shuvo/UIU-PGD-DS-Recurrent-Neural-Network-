"""Teacher Forcing — ট্রেনিংয়ে Decoder-কে আগের ধাপের সঠিক উত্তর দেওয়া।
তুলনা: tf_ratio = 0.0 (কখনো নয়), 0.5, 1.0 (সবসময়)। মূল্যায়ন সবসময় বিনা-সাহায্যে।
"""
import random
import torch
from torch import nn

V, L, SOS = 11, 5, 0

class Seq2Seq(nn.Module):
    def __init__(self, hidden=64):
        super().__init__()
        self.emb_e, self.emb_d = nn.Embedding(V, 32), nn.Embedding(V, 32)
        self.enc, self.dec = nn.GRU(32, hidden, batch_first=True), nn.GRU(32, hidden, batch_first=True)
        self.out = nn.Linear(hidden, V)
    def forward(self, src, tgt=None, tf_ratio=0.0):
        _, h = self.enc(self.emb_e(src))
        inp, logits_all = torch.full((src.size(0), 1), SOS), []
        for t in range(L):
            o, h = self.dec(self.emb_d(inp), h)
            logits = self.out(o); logits_all.append(logits)
            use_teacher = tgt is not None and random.random() < tf_ratio
            inp = tgt[:, t : t + 1] if use_teacher else logits.argmax(-1)
        return torch.cat(logits_all, 1)

def batch(n):
    s = torch.randint(1, V, (n, L)); return s, s.flip(1)

for ratio in (0.0, 0.5, 1.0):
    torch.manual_seed(0); random.seed(0)
    m = Seq2Seq(); opt = torch.optim.Adam(m.parameters(), lr=3e-3)
    for _ in range(500):
        s, t = batch(64)
        opt.zero_grad()
        nn.functional.cross_entropy(m(s, t, ratio).reshape(-1, V), t.reshape(-1)).backward()
        opt.step()
    s, t = batch(500)
    with torch.no_grad():
        acc = (m(s).argmax(-1) == t).all(1).float().mean().item()
    print(f"tf_ratio={ratio:.1f}  পুরো-সিকোয়েন্স accuracy={acc:.3f}")
