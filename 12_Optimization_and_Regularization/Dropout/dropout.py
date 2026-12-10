"""Dropout — ট্রেনিংয়ে এলোমেলোভাবে কিছু নিউরন বন্ধ রেখে overfitting কমানো।
RNN-এ সাধারণত লেয়ারের মাঝে ও শেষ আউটপুটে dropout দেওয়া হয় (সময়-ধাপের মাঝে নয়)।
পরীক্ষা: ছোট train সেট (৮০ নমুনা) + noise → dropout ছাড়া ও সহ তুলনা।
"""
import torch
from torch import nn

torch.manual_seed(0)
def make(n):
    x = torch.randn(n, 20, 5)
    y = (x[:, :, 0].sum(1) > 0).long()                   # শুধু ফিচার ০ কাজের, বাকি ৪টি noise
    return x, y
x_tr, y_tr = make(80); x_te, y_te = make(1000)

class Net(nn.Module):
    def __init__(self, p):
        super().__init__()
        self.lstm = nn.LSTM(5, 128, num_layers=2, batch_first=True, dropout=p)  # লেয়ারের মাঝে dropout
        self.drop = nn.Dropout(p)                                              # শেষ আউটপুটে dropout
        self.fc = nn.Linear(128, 2)
    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(self.drop(out[:, -1]))

for p in (0.0, 0.5):
    torch.manual_seed(0)
    m = Net(p); opt = torch.optim.Adam(m.parameters(), lr=5e-3)
    for _ in range(200):
        m.train()                                        # train মোডে dropout সক্রিয়
        opt.zero_grad()
        nn.functional.cross_entropy(m(x_tr), y_tr).backward()
        opt.step()
    m.eval()                                             # eval মোডে dropout বন্ধ — ভুলে গেলে ফল খারাপ হয়
    with torch.no_grad():
        tr = (m(x_tr).argmax(1) == y_tr).float().mean().item()
        te = (m(x_te).argmax(1) == y_te).float().mean().item()
    print(f"dropout={p}  train acc={tr:.3f}  test acc={te:.3f}  gap={tr-te:.3f}")
print("নোট: ছোট কৃত্রিম ডেটায় পার্থক্য ছোট হতে পারে; seed/ডেটা বদলে নিজে পরীক্ষা করে দেখুন।")
