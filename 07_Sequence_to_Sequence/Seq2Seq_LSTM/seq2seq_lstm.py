"""Seq2Seq (LSTM) — Encoder-Decoder সিকোয়েন্স-টু-সিকোয়েন্স।
কাজ: ৫টি অঙ্কের একটি সিকোয়েন্স উল্টো করে আউটপুট দেওয়া (যেমন 3 1 4 1 5 → 5 1 4 1 3)।
Encoder পুরো ইনপুট পড়ে একটি state বানায়; Decoder সেই state থেকে একে একে আউটপুট বানায়।
"""
import random
import torch
from torch import nn

torch.manual_seed(0); random.seed(0)
V, L, SOS = 11, 5, 0                       # শব্দভান্ডার (০ = শুরুর চিহ্ন, ১–১০ = অঙ্ক), দৈর্ঘ্য

def make_batch(n):
    src = torch.randint(1, V, (n, L))
    return src, src.flip(1)                # লক্ষ্য = উল্টো সিকোয়েন্স

class Seq2Seq(nn.Module):
    def __init__(self, hidden=64):
        super().__init__()
        self.emb_e, self.emb_d = nn.Embedding(V, 32), nn.Embedding(V, 32)
        self.enc = nn.LSTM(32, hidden, batch_first=True)
        self.dec = nn.LSTM(32, hidden, batch_first=True)
        self.out = nn.Linear(hidden, V)
    def forward(self, src, tgt=None, tf_ratio=0.0):
        _, state = self.enc(self.emb_e(src))          # Encoder-এর শেষ state = context
        inp = torch.full((src.size(0), 1), SOS)       # Decoder শুরু হয় SOS দিয়ে
        logits_all = []
        for t in range(L):
            o, state = self.dec(self.emb_d(inp), state)   # এক ধাপ ডিকোড
            logits = self.out(o)                          # (B, 1, V)
            logits_all.append(logits)
            if tgt is not None and random.random() < tf_ratio:
                inp = tgt[:, t : t + 1]                   # Teacher forcing: সঠিক উত্তর দিই
            else:
                inp = logits.argmax(-1)                   # নিজের অনুমানই পরের ইনপুট
        return torch.cat(logits_all, 1)                   # (B, L, V)

model = Seq2Seq()
opt = torch.optim.Adam(model.parameters(), lr=3e-3)
for step in range(600):
    src, tgt = make_batch(64)
    opt.zero_grad()
    loss = nn.functional.cross_entropy(model(src, tgt, tf_ratio=0.5).reshape(-1, V), tgt.reshape(-1))
    loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    if step % 200 == 199:
        print(f"step {step+1}  loss={loss.item():.3f}")

src, tgt = make_batch(500)
with torch.no_grad():
    pred = model(src).argmax(-1)                          # মূল্যায়নে কোনো সাহায্য নেই
print("পুরো সিকোয়েন্স সঠিক:", (pred == tgt).all(1).float().mean().item())
print("উদাহরণ:", src[0].tolist(), "→", pred[0].tolist())
