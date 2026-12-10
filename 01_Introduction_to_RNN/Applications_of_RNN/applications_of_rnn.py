"""RNN-এর প্রয়োগ: একই RNN-এর উপর দুটি head —
(ক) সিকোয়েন্স ক্লাসিফিকেশন, (খ) প্রতি ধাপে ট্যাগিং।
কাজ: ধনাত্মক সংখ্যা বেশি না ঋণাত্মক (ক), এবং এখন পর্যন্ত যোগফল ধনাত্মক কিনা (খ)।
"""
import torch
from torch import nn

torch.manual_seed(0)
x = torch.randn(1000, 8, 1)
y_cls = (x.sum((1, 2)) > 0).long()                 # (ক) পুরো সিকোয়েন্সের লেবেল
y_tag = (x.cumsum(1).squeeze(-1) > 0).long()       # (খ) প্রতি ধাপের লেবেল

class Multi(nn.Module):
    def __init__(self):
        super().__init__()
        self.rnn = nn.GRU(1, 16, batch_first=True)
        self.cls_head = nn.Linear(16, 2)  # শেষ হিডেন থেকে ক্লাস
        self.tag_head = nn.Linear(16, 2)  # প্রতিটি ধাপ থেকে ট্যাগ
    def forward(self, x):
        out, h = self.rnn(x)
        return self.cls_head(h[-1]), self.tag_head(out)

model = Multi()
opt = torch.optim.Adam(model.parameters(), lr=1e-2)
for epoch in range(100):
    opt.zero_grad()
    c, t = model(x)
    loss = nn.functional.cross_entropy(c, y_cls) + nn.functional.cross_entropy(t.reshape(-1, 2), y_tag.reshape(-1))
    loss.backward()
    opt.step()

c, t = model(x)
print("ক্লাসিফিকেশন accuracy:", (c.argmax(1) == y_cls).float().mean().item())
print("ট্যাগিং accuracy      :", (t.argmax(-1) == y_tag).float().mean().item())
