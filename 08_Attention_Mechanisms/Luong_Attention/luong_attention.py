"""Luong (Multiplicative) Attention।
score(s_t, h_i) = s_tᵀ W h_i   ('general'), বা s_t · h_i ('dot')
ক্রম: আগে decoder ধাপ চলে → বর্তমান state দিয়ে attention → [context; s_t] থেকে আউটপুট।
কাজ: ৬টি অঙ্ক উল্টে দেওয়া।
"""
import torch
from torch import nn

torch.manual_seed(0)
V, L, SOS, H = 11, 6, 0, 64

class LuongAttention(nn.Module):
    def __init__(self, hidden, kind="general"):
        super().__init__()
        self.kind = kind
        if kind == "general":
            self.W = nn.Linear(hidden, hidden, bias=False)
    def forward(self, s, enc_out):                       # s: (B,H) বর্তমান decoder state
        keys = self.W(enc_out) if self.kind == "general" else enc_out
        score = torch.bmm(keys, s.unsqueeze(-1)).squeeze(-1)   # (B,T)
        alpha = torch.softmax(score, dim=1)
        return torch.bmm(alpha.unsqueeze(1), enc_out).squeeze(1), alpha

class Model(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.emb_e, self.emb_d = nn.Embedding(V, 32), nn.Embedding(V, 32)
        self.enc = nn.GRU(32, H, batch_first=True)
        self.dec = nn.GRUCell(32, H)
        self.attn = LuongAttention(H, kind)
        self.concat = nn.Linear(2 * H, H)
        self.out = nn.Linear(H, V)
    def forward(self, src, tgt=None):
        enc_out, h = self.enc(self.emb_e(src))
        s, tok = h[0], torch.full((src.size(0),), SOS)
        res = []
        for t in range(L):
            s = self.dec(self.emb_d(tok), s)                       # ১) আগে decoder ধাপ
            context, _ = self.attn(s, enc_out)                     # ২) তারপর attention
            att_h = torch.tanh(self.concat(torch.cat([context, s], -1)))   # ৩) context+state মিশ্রণ
            logits = self.out(att_h); res.append(logits)
            tok = tgt[:, t] if tgt is not None else logits.argmax(-1)
        return torch.stack(res, 1)

for kind in ("dot", "general"):
    torch.manual_seed(0)
    m = Model(kind); opt = torch.optim.Adam(m.parameters(), lr=3e-3)
    for _ in range(500):
        src = torch.randint(1, V, (64, L)); tgt = src.flip(1)
        opt.zero_grad()
        nn.functional.cross_entropy(m(src, tgt).reshape(-1, V), tgt.reshape(-1)).backward()
        opt.step()
    src = torch.randint(1, V, (500, L))
    with torch.no_grad():
        acc = (m(src).argmax(-1) == src.flip(1)).all(1).float().mean().item()
    print(f"Luong ({kind}) পুরো-সিকোয়েন্স accuracy = {acc:.3f}")
