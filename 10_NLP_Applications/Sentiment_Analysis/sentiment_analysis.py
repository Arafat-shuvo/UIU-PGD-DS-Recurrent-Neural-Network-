"""Sentiment Analysis — বাক্য ইতিবাচক না নেতিবাচক? (Embedding → LSTM → শেষ hidden → ক্লাস)
ডেটা: টেমপ্লেট থেকে বানানো ছোট কৃত্রিম বাক্য (ইন্টারনেট ছাড়াই চলে)। 'not' উল্টে দেয় — ক্রম বোঝা জরুরি।
"""
import random
import torch
from torch import nn

random.seed(0); torch.manual_seed(0)
pos, neg = ["good", "great", "excellent", "nice"], ["bad", "poor", "terrible", "awful"]
subj = ["the movie", "this food", "the service", "that book"]

def sample():
    s, w = random.choice(subj), random.choice(pos + neg)
    negated = random.random() < 0.3                          # ৩০% বাক্যে 'not'
    label = (w in pos) ^ negated                             # not থাকলে অর্থ উল্টে যায়
    return f"{s} is {'not ' if negated else ''}{w}", int(label)

data = [sample() for _ in range(2000)]
vocab = {w: i + 1 for i, w in enumerate(sorted({w for s, _ in data for w in s.split()}))}  # ০ = padding

def encode(s, L=6):
    ids = [vocab.get(w, 0) for w in s.split()]
    return ids + [0] * (L - len(ids))                        # ডান-দিকে padding

X = torch.tensor([encode(s) for s, _ in data]); y = torch.tensor([l for _, l in data])
lens = (X != 0).sum(1)

class Sentiment(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(len(vocab) + 1, 16, padding_idx=0)
        self.lstm = nn.LSTM(16, 32, batch_first=True)
        self.fc = nn.Linear(32, 2)
    def forward(self, x, lens):
        packed = nn.utils.rnn.pack_padded_sequence(self.emb(x), lens.cpu(), batch_first=True, enforce_sorted=False)
        _, (h, _) = self.lstm(packed)                        # padding হিসাব থেকে বাদ
        return self.fc(h[-1])

m = Sentiment(); opt = torch.optim.Adam(m.parameters(), lr=1e-2)
for _ in range(80):
    opt.zero_grad(); nn.functional.cross_entropy(m(X[:1600], lens[:1600]), y[:1600]).backward(); opt.step()
acc = (m(X[1600:], lens[1600:]).argmax(1) == y[1600:]).float().mean().item()
print("test accuracy:", round(acc, 3))

for s in ["the movie is great", "the movie is not great", "this food is not terrible"]:
    x = torch.tensor([encode(s)])
    p = torch.softmax(m(x, (x != 0).sum(1)), -1)[0, 1].item()
    print(f"'{s}' → ইতিবাচক সম্ভাবনা {p:.2f}")
