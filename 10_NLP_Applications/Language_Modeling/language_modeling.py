"""Language Modeling (অক্ষর-স্তর) — প্রতিটি অক্ষরের পরে কোন অক্ষর আসবে তা শেখা।
মূল্যায়ন: Perplexity = exp(গড় cross-entropy loss) — যত কম, তত ভালো।
"""
import math
import torch
from torch import nn

torch.manual_seed(0)
text = ("the quick brown fox jumps over the lazy dog. " * 40 +
        "a recurrent network reads text one character at a time. " * 40)
chars = sorted(set(text))
stoi = {c: i for i, c in enumerate(chars)}           # অক্ষর → সংখ্যা
data = torch.tensor([stoi[c] for c in text])

split = int(len(data) * 0.9)
train, val = data[:split], data[split:]

class CharLM(nn.Module):
    def __init__(self, V, emb=32, hidden=128):
        super().__init__()
        self.emb = nn.Embedding(V, emb)
        self.lstm = nn.LSTM(emb, hidden, batch_first=True)
        self.fc = nn.Linear(hidden, V)
    def forward(self, x):
        out, _ = self.lstm(self.emb(x))
        return self.fc(out)                           # প্রতি ধাপে পরের অক্ষরের স্কোর

def batches(d, seq=40, bs=32):
    ix = torch.randint(0, len(d) - seq - 1, (bs,))
    x = torch.stack([d[i : i + seq] for i in ix])
    y = torch.stack([d[i + 1 : i + seq + 1] for i in ix])   # লক্ষ্য = এক ধাপ ডানে সরানো
    return x, y

m = CharLM(len(chars)); opt = torch.optim.Adam(m.parameters(), lr=5e-3)
for step in range(300):
    x, y = batches(train)
    opt.zero_grad()
    loss = nn.functional.cross_entropy(m(x).reshape(-1, len(chars)), y.reshape(-1))
    loss.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()

with torch.no_grad():
    x, y = batches(val, bs=64)
    val_loss = nn.functional.cross_entropy(m(x).reshape(-1, len(chars)), y.reshape(-1)).item()
print(f"শব্দভান্ডার={len(chars)}  val loss={val_loss:.3f}  perplexity={math.exp(val_loss):.2f}")
print(f"(এলোমেলো অনুমানের perplexity = {len(chars)})")
