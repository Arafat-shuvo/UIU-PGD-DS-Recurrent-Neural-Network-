"""Encoder-Decoder — আলাদা দুটি ক্লাস; মাঝখানের context vector-এর shape দেখানো।
দুই দিকের দৈর্ঘ্য আলাদা হতে পারে (এখানে ইনপুট ৭, আউটপুট ৪)।
"""
import torch
from torch import nn

torch.manual_seed(0)

class Encoder(nn.Module):
    def __init__(self, vocab, emb, hidden):
        super().__init__()
        self.emb = nn.Embedding(vocab, emb)
        self.gru = nn.GRU(emb, hidden, batch_first=True)
    def forward(self, src):
        outputs, h = self.gru(self.emb(src))   # outputs: প্রতি ধাপের, h: শেষ state (context)
        return outputs, h

class Decoder(nn.Module):
    def __init__(self, vocab, emb, hidden):
        super().__init__()
        self.emb = nn.Embedding(vocab, emb)
        self.gru = nn.GRU(emb, hidden, batch_first=True)
        self.fc = nn.Linear(hidden, vocab)
    def forward(self, token, h):               # token: (B,1) — একটি ধাপ
        o, h = self.gru(self.emb(token), h)
        return self.fc(o), h

enc, dec = Encoder(50, 16, 32), Decoder(60, 16, 32)
src = torch.randint(0, 50, (3, 7))             # ইনপুট দৈর্ঘ্য ৭
enc_out, context = enc(src)
print("Encoder সব আউটপুট:", tuple(enc_out.shape), "| context:", tuple(context.shape))

h, tok, outs = context, torch.zeros(3, 1, dtype=torch.long), []
for _ in range(4):                             # আউটপুট দৈর্ঘ্য ৪
    logits, h = dec(tok, h)
    tok = logits.argmax(-1)
    outs.append(tok)
print("Decoder আউটপুট shape:", tuple(torch.cat(outs, 1).shape))
