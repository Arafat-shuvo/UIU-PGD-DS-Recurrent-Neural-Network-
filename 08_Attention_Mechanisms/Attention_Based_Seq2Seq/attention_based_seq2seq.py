"""Attention-সহ Seq2Seq বনাম Attention-ছাড়া Seq2Seq — লম্বা সিকোয়েন্সে (১২টি অঙ্ক) পার্থক্য।
Attention ছাড়া মডেলকে সবকিছু একটিমাত্র context vector-এ ঢোকাতে হয়; Attention-এ প্রতি ধাপে প্রয়োজনমতো দেখা যায়।
"""
import torch
from torch import nn

V, L, SOS, H = 11, 12, 0, 64

class Seq2Seq(nn.Module):
    def __init__(self, use_attn):
        super().__init__()
        self.use_attn = use_attn
        self.emb_e, self.emb_d = nn.Embedding(V, 32), nn.Embedding(V, 32)
        self.enc = nn.GRU(32, H, batch_first=True)
        self.dec = nn.GRUCell(32 + (H if use_attn else 0), H)
        self.out = nn.Linear(H, V)
    def forward(self, src, tgt=None):
        enc_out, h = self.enc(self.emb_e(src))
        s, tok, res = h[0], torch.full((src.size(0),), SOS), []
        for t in range(L):
            x = self.emb_d(tok)
            if self.use_attn:                                  # dot-product attention
                alpha = torch.softmax(torch.bmm(enc_out, s.unsqueeze(-1)).squeeze(-1), 1)
                x = torch.cat([x, torch.bmm(alpha.unsqueeze(1), enc_out).squeeze(1)], -1)
            s = self.dec(x, s)
            logits = self.out(s); res.append(logits)
            tok = tgt[:, t] if tgt is not None else logits.argmax(-1)
        return torch.stack(res, 1)

for use_attn in (False, True):
    torch.manual_seed(0)
    m = Seq2Seq(use_attn); opt = torch.optim.Adam(m.parameters(), lr=3e-3)
    for _ in range(800):
        src = torch.randint(1, V, (64, L)); tgt = src.flip(1)
        opt.zero_grad()
        nn.functional.cross_entropy(m(src, tgt).reshape(-1, V), tgt.reshape(-1)).backward()
        opt.step()
    src = torch.randint(1, V, (500, L))
    with torch.no_grad():
        pred = m(src).argmax(-1)
    tok_acc = (pred == src.flip(1)).float().mean().item()
    print(f"Attention={use_attn!s:5}  টোকেন accuracy = {tok_acc:.3f}")
