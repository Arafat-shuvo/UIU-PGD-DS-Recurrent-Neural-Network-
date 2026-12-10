"""Bidirectional LSTM — দুই দিক থেকে সিকোয়েন্স পড়া।
কাজ: প্রতিটি ধাপে বলা 'পরের মান বর্তমানের চেয়ে বড় কিনা' — এর জন্য ভবিষ্যৎ দরকার,
তাই একমুখি মডেল পারে না, দ্বিমুখী পারে।
"""
import torch
from torch import nn

torch.manual_seed(0)
x = torch.randn(1500, 10, 1)
y = torch.zeros(1500, 10, dtype=torch.long)
y[:, :-1] = (x[:, 1:, 0] > x[:, :-1, 0]).long()   # লেবেল: পরের ধাপ বড় কিনা

class Tagger(nn.Module):
    def __init__(self, bidirectional):
        super().__init__()
        self.rnn = nn.LSTM(1, 16, batch_first=True, bidirectional=bidirectional)
        d = 2 if bidirectional else 1              # দুই দিক হলে আউটপুট দ্বিগুণ চওড়া
        self.fc = nn.Linear(16 * d, 2)
    def forward(self, x):
        out, _ = self.rnn(x)                       # (B, T, 16*d): [সামনে | পেছনে] জোড়া
        return self.fc(out)

def run(bi):
    torch.manual_seed(0)
    m = Tagger(bi)
    opt = torch.optim.Adam(m.parameters(), lr=1e-2)
    for _ in range(150):
        opt.zero_grad()
        loss = nn.functional.cross_entropy(m(x[:1200]).reshape(-1, 2), y[:1200].reshape(-1))
        loss.backward(); opt.step()
    pred = m(x[1200:]).argmax(-1)[:, :-1]
    return (pred == y[1200:, :-1]).float().mean().item()

print("একমুখী  accuracy:", round(run(False), 3))
print("দ্বিমুখী accuracy:", round(run(True), 3))
