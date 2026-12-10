"""Text Generation — অক্ষর-স্তরের GRU ট্রেন করে নতুন টেক্সট বানানো।
temperature: কম → নিরাপদ/পুনরাবৃত্ত, বেশি → বৈচিত্র্যময় কিন্তু ভুলের সম্ভাবনা বেশি।
"""
import torch
from torch import nn

torch.manual_seed(0)
text = "recurrent networks learn patterns in sequences. they remember what they have read. " * 60
chars = sorted(set(text)); stoi = {c: i for i, c in enumerate(chars)}; itos = dict(enumerate(chars))
data = torch.tensor([stoi[c] for c in text])

class Gen(nn.Module):
    def __init__(self, V):
        super().__init__()
        self.emb, self.gru, self.fc = nn.Embedding(V, 32), nn.GRU(32, 128, batch_first=True), nn.Linear(128, V)
    def forward(self, x, h=None):
        out, h = self.gru(self.emb(x), h)
        return self.fc(out), h

m = Gen(len(chars)); opt = torch.optim.Adam(m.parameters(), lr=5e-3)
for _ in range(300):
    ix = torch.randint(0, len(data) - 41, (32,))
    x = torch.stack([data[i : i + 40] for i in ix]); y = torch.stack([data[i + 1 : i + 41] for i in ix])
    opt.zero_grad()
    nn.functional.cross_entropy(m(x)[0].reshape(-1, len(chars)), y.reshape(-1)).backward()
    opt.step()

@torch.no_grad()
def generate(prompt, n=80, temperature=1.0):
    x = torch.tensor([[stoi[c] for c in prompt]])
    logits, h = m(x)                                   # প্রম্পট পড়ে state বানাই
    out = prompt
    for _ in range(n):
        probs = torch.softmax(logits[0, -1] / temperature, -1)   # temperature দিয়ে বণ্টন বদলাই
        nxt = torch.multinomial(probs, 1)                        # সম্ভাবনা অনুযায়ী নমুনা
        out += itos[nxt.item()]
        logits, h = m(nxt.view(1, 1), h)                         # নতুন অক্ষর + আগের state
    return out

for T in (0.5, 1.0):
    print(f"--- temperature={T} ---")
    print(generate("recurrent ", temperature=T))
