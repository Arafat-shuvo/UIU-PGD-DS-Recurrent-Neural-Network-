"""Feedforward বনাম Recurrent — যেখানে ক্রম (order) গুরুত্বপূর্ণ, সেখানে কে ভালো?

কাজ: সিকোয়েন্সের প্রথম অর্ধেকের যোগফল > দ্বিতীয় অর্ধেকের যোগফল কিনা (০/১)।
ফিডফরওয়ার্ড মডেলকে গড় (mean) দিলে ক্রম হারিয়ে যায়, তাই সে পারে না।
"""
import torch
from torch import nn

torch.manual_seed(0)
T = 10

# ধাপ ১: কৃত্রিম ডেটা বানাই
def make_data(n):
    x = torch.randn(n, T, 1)
    y = (x[:, : T // 2].sum((1, 2)) > x[:, T // 2 :].sum((1, 2))).long()
    return x, y

x_tr, y_tr = make_data(2000)
x_te, y_te = make_data(500)

# ধাপ ২: দুটি মডেল
class FF(nn.Module):  # ক্রম-অন্ধ: শুধু গড় দেখে
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(1, 16), nn.ReLU(), nn.Linear(16, 2))
    def forward(self, x):
        return self.net(x.mean(1))  # সময়ের অক্ষে গড় → ক্রমের তথ্য শেষ

class RNNNet(nn.Module):  # ক্রম-সচেতন
    def __init__(self):
        super().__init__()
        self.rnn = nn.RNN(1, 16, batch_first=True)
        self.fc = nn.Linear(16, 2)
    def forward(self, x):
        _, h = self.rnn(x)
        return self.fc(h[-1])

# ধাপ ৩: ট্রেনিং ও পরীক্ষা
def run(model):
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    for _ in range(150):
        opt.zero_grad()
        loss = nn.functional.cross_entropy(model(x_tr), y_tr)
        loss.backward()
        opt.step()
    return (model(x_te).argmax(1) == y_te).float().mean().item()

print(f"Feedforward accuracy: {run(FF()):.2f}")
print(f"RNN accuracy:         {run(RNNNet()):.2f}")
