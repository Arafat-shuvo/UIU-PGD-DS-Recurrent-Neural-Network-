"""Next Word Prediction — শব্দ-স্তরের LSTM; কয়েকটি শব্দ দিলে পরের সম্ভাব্য শব্দ (top-3) বলা।"""
import torch
from torch import nn

torch.manual_seed(0)
sentences = [
    "i love deep learning", "i love recurrent networks", "recurrent networks process sequences",
    "deep learning needs data", "sequences have order", "i study deep learning every day",
    "lstm networks remember long sequences", "gru networks are simpler than lstm networks",
] * 30
words = sorted({w for s in sentences for w in s.split()})
stoi = {w: i for i, w in enumerate(words)}; itos = dict(enumerate(words))

# প্রতিটি বাক্যের প্রিফিক্স → পরের শব্দ
X, y = [], []
for s in sentences:
    ids = [stoi[w] for w in s.split()]
    for i in range(1, len(ids)):
        X.append([0] * (4 - min(i, 4)) + ids[max(0, i - 4) : i])   # বাঁ-দিকে ০ দিয়ে padding (সর্বোচ্চ ৪ শব্দ)
        y.append(ids[i])
X, y = torch.tensor(X), torch.tensor(y)

class NWP(nn.Module):
    def __init__(self, V):
        super().__init__()
        self.emb, self.lstm, self.fc = nn.Embedding(V, 24), nn.LSTM(24, 64, batch_first=True), nn.Linear(64, V)
    def forward(self, x):
        _, (h, _) = self.lstm(self.emb(x))
        return self.fc(h[-1])

m = NWP(len(words)); opt = torch.optim.Adam(m.parameters(), lr=1e-2)
for _ in range(100):
    opt.zero_grad(); nn.functional.cross_entropy(m(X), y).backward(); opt.step()

def predict(prefix, k=3):
    ids = [stoi[w] for w in prefix.split()][-4:]
    x = torch.tensor([[0] * (4 - len(ids)) + ids])
    p = torch.softmax(m(x), -1)[0]
    top = p.topk(k)
    return [(itos[i.item()], round(v.item(), 2)) for v, i in zip(top.values, top.indices)]

for prefix in ["i love", "recurrent networks", "deep learning", "lstm networks"]:
    print(f"'{prefix}' → {predict(prefix)}")
