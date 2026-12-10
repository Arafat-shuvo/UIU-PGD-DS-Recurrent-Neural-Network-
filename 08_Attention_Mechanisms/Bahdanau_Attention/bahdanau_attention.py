"""Bahdanau (Additive) Attention।
score(s_(t-1), h_i) = vᵀ tanh(W₁ s_(t-1) + W₂ h_i)
ক্রম: আগের decoder state দিয়ে attention → context → context+embedding দিয়ে decoder চলে।
কাজ: ৬টি অঙ্ক উল্টে দেওয়া।
"""
import torch
from torch import nn

torch.manual_seed(0)
V, L, SOS, H = 11, 6, 0, 64

class BahdanauAttention(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.W1, self.W2 = nn.Linear(hidden, hidden), nn.Linear(hidden, hidden)
        self.v = nn.Linear(hidden, 1, bias=False)
    def forward(self, s_prev, enc_out):                 # s_prev: (B,H), enc_out: (B,T,H)
        score = self.v(torch.tanh(self.W1(s_prev).unsqueeze(1) + self.W2(enc_out)))  # (B,T,1)
        alpha = torch.softmax(score, dim=1)             # সময়ের অক্ষে softmax
        return (alpha * enc_out).sum(1), alpha.squeeze(-1)   # context (B,H), ওজন (B,T)

class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb_e, self.emb_d = nn.Embedding(V, 32), nn.Embedding(V, 32)
        self.enc = nn.GRU(32, H, batch_first=True)
        self.attn = BahdanauAttention(H)
        self.dec = nn.GRUCell(32 + H, H)                # ইনপুট = embedding + context
        self.out = nn.Linear(H, V)
    def forward(self, src, tgt=None):
        enc_out, h = self.enc(self.emb_e(src))
        s = h[0]
        tok = torch.full((src.size(0),), SOS)
        logits_all, alphas = [], []
        for t in range(L):
            context, alpha = self.attn(s, enc_out)      # ১) attention
            s = self.dec(torch.cat([self.emb_d(tok), context], -1), s)   # ২) decoder ধাপ
            logits = self.out(s); logits_all.append(logits); alphas.append(alpha)
            tok = tgt[:, t] if tgt is not None else logits.argmax(-1)    # ট্রেনিংয়ে teacher forcing
        return torch.stack(logits_all, 1), torch.stack(alphas, 1)

m = Model(); opt = torch.optim.Adam(m.parameters(), lr=3e-3)
for step in range(500):
    src = torch.randint(1, V, (64, L)); tgt = src.flip(1)
    opt.zero_grad()
    nn.functional.cross_entropy(m(src, tgt)[0].reshape(-1, V), tgt.reshape(-1)).backward()
    opt.step()

src = torch.randint(1, V, (500, L)); tgt = src.flip(1)
with torch.no_grad():
    logits, alphas = m(src)
print("পুরো-সিকোয়েন্স accuracy:", (logits.argmax(-1) == tgt).all(1).float().mean().item())
print("প্রতিটি আউটপুট ধাপে সর্বোচ্চ মনোযোগের ইনপুট-ধাপ:", alphas[0].argmax(-1).tolist(), "(আদর্শ হলে প্রায় [5,4,3,2,1,0] — উল্টো ক্রম)")
