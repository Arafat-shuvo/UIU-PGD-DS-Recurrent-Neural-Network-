"""Text Classification (বিষয়ভিত্তিক) — Bidirectional GRU + mean pooling।
বিষয়: sports / tech / food। ডেটা টেমপ্লেট থেকে কৃত্রিমভাবে বানানো।
"""
import random
import torch
from torch import nn

random.seed(0); torch.manual_seed(0)
topics = {
    0: ["the team won the match", "the player scored a goal", "the coach praised the team"],   # sports
    1: ["the model uses a neural network", "the code runs on the gpu", "the software has a bug"],  # tech
    2: ["the soup tastes delicious", "she baked a sweet cake", "the chef cooked fresh pasta"],    # food
}
fillers = ["today", "again", "really", "yesterday", ""]

data = []
for _ in range(1500):
    label = random.randrange(3)
    s = random.choice(topics[label])
    s = (s + " " + random.choice(fillers)).strip()
    data.append((s, label))

vocab = {w: i + 1 for i, w in enumerate(sorted({w for s, _ in data for w in s.split()}))}
L = 8
X = torch.tensor([[vocab[w] for w in s.split()] + [0] * (L - len(s.split())) for s, _ in data])
y = torch.tensor([l for _, l in data])
mask = (X != 0).float().unsqueeze(-1)                          # সত্যিকারের শব্দ ১, padding ০

class Classifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(len(vocab) + 1, 24, padding_idx=0)
        self.gru = nn.GRU(24, 32, batch_first=True, bidirectional=True)
        self.fc = nn.Linear(64, 3)
    def forward(self, x, mask):
        out, _ = self.gru(self.emb(x))                         # (B, L, 64)
        pooled = (out * mask).sum(1) / mask.sum(1)             # padding বাদ দিয়ে গড়
        return self.fc(pooled)

m = Classifier(); opt = torch.optim.Adam(m.parameters(), lr=1e-2)
for _ in range(60):
    opt.zero_grad(); nn.functional.cross_entropy(m(X[:1200], mask[:1200]), y[:1200]).backward(); opt.step()
acc = (m(X[1200:], mask[1200:]).argmax(1) == y[1200:]).float().mean().item()
print("test accuracy:", round(acc, 3))
