"""Deep LSTM — একাধিক লেয়ার স্ট্যাক করা। নিচের লেয়ারের আউটপুট ওপরের লেয়ারের ইনপুট।
সাথে লেয়ারগুলোর মাঝে dropout (শুধু ট্রেনিংয়ে সক্রিয়)।
"""
import torch
from torch import nn

torch.manual_seed(0)

class DeepModel(nn.Module):
    def __init__(self, num_layers):
        super().__init__()
        self.rnn = nn.LSTM(4, 32, num_layers=num_layers, batch_first=True,
                         dropout=0.2 if num_layers > 1 else 0.0)
        self.fc = nn.Linear(32, 2)
    def forward(self, x):
        out, _ = self.rnn(x)
        return self.fc(out[:, -1])          # শেষ ধাপের শীর্ষ-লেয়ারের আউটপুট

x = torch.randn(1500, 15, 4)
y = (x[:, :, 0] * x[:, :, 1]).sum(1).gt(0).long()   # দুই ফিচারের গুণফলের যোগ > 0

for L in (1, 3):
    torch.manual_seed(0)
    m = DeepModel(L)
    opt = torch.optim.Adam(m.parameters(), lr=5e-3)
    for _ in range(200):
        opt.zero_grad()
        nn.functional.cross_entropy(m(x[:1200]), y[:1200]).backward()
        nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
    m.eval()                                 # ইভ্যালুয়েশনে dropout বন্ধ
    acc = (m(x[1200:]).argmax(1) == y[1200:]).float().mean().item()
    print(f"লেয়ার={L}  প্যারামিটার={sum(p.numel() for p in m.parameters())}  test_acc={acc:.3f}")
