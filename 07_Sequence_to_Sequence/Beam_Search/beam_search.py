"""Beam Search — প্রতি ধাপে সেরা k টি আংশিক উত্তর ধরে রেখে ডিকোড করা (greedy-র চেয়ে ভালো ফল পেতে)।
এখানে ছোট একটি GRU Seq2Seq ট্রেন করে greedy ও beam search তুলনা করা হয়েছে।
"""
import torch
from torch import nn

torch.manual_seed(0)
V, L, SOS = 11, 5, 0

class Seq2Seq(nn.Module):
    def __init__(self, hidden=64):
        super().__init__()
        self.emb_e, self.emb_d = nn.Embedding(V, 32), nn.Embedding(V, 32)
        self.enc, self.dec = nn.GRU(32, hidden, batch_first=True), nn.GRU(32, hidden, batch_first=True)
        self.out = nn.Linear(hidden, V)
    def encode(self, src):
        return self.enc(self.emb_e(src))[1]
    def step(self, tok, h):                       # এক ধাপ: log-probability ফেরত
        o, h = self.dec(self.emb_d(tok), h)
        return torch.log_softmax(self.out(o[:, 0]), -1), h

# --- ট্রেনিং (teacher forcing সহ) ---
m = Seq2Seq(); opt = torch.optim.Adam(m.parameters(), lr=3e-3)
for _ in range(500):
    src = torch.randint(1, V, (64, L)); tgt = src.flip(1)
    h = m.encode(src); tok = torch.full((64, 1), SOS); loss = 0
    for t in range(L):
        lp, h = m.step(tok, h)
        loss = loss + nn.functional.nll_loss(lp, tgt[:, t])
        tok = tgt[:, t : t + 1]
    opt.zero_grad(); (loss / L).backward(); opt.step()

# --- ডিকোডিং ---
@torch.no_grad()
def greedy(src):
    h = m.encode(src); tok = torch.full((1, 1), SOS); seq = []
    for _ in range(L):
        lp, h = m.step(tok, h); tok = lp.argmax(-1, keepdim=True); seq.append(tok.item())
    return seq

@torch.no_grad()
def beam_search(src, k=3):
    h0 = m.encode(src)
    beams = [(0.0, [], h0, torch.full((1, 1), SOS))]       # (মোট log-prob, টোকেন, state, শেষ টোকেন)
    for _ in range(L):
        cand = []
        for score, seq, h, tok in beams:
            lp, h_new = m.step(tok, h)
            top_lp, top_id = lp[0].topk(k)                   # প্রতিটি beam থেকে সেরা k
            for l, i in zip(top_lp, top_id):
                cand.append((score + l.item(), seq + [i.item()], h_new, i.view(1, 1)))
        beams = sorted(cand, key=lambda b: b[0], reverse=True)[:k]   # সব প্রার্থী থেকে সেরা k
    return beams[0][1]

correct_g = correct_b = 0
for _ in range(200):
    src = torch.randint(1, V, (1, L)); gold = src.flip(1)[0].tolist()
    correct_g += greedy(src) == gold
    correct_b += beam_search(src, k=3) == gold
print("Greedy accuracy:", correct_g / 200)
print("Beam(k=3) accuracy:", correct_b / 200)
