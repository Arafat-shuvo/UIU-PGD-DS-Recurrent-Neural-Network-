"""GRU — PyTorch-এ ক্লাসিফায়ার + ট্রেনিং। কাজ: সিকোয়েন্সে ০.৫-এর বেশি মান ৬টির বেশি কিনা (গণনার স্মৃতি লাগে)।"""
import torch
from torch import nn

torch.manual_seed(0)
x = torch.rand(3000, 12, 1)
y = ((x > 0.5).sum((1, 2)) > 6).long()          # গণনা করে সীমার সাথে তুলনা
x_tr, y_tr, x_te, y_te = x[:2400], y[:2400], x[2400:], y[2400:]

class GRUClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.gru = nn.GRU(1, 32, batch_first=True)
        self.fc = nn.Linear(32, 2)
    def forward(self, x):
        _, h = self.gru(x)
        return self.fc(h[-1])

model = GRUClassifier()
opt = torch.optim.Adam(model.parameters(), lr=1e-2)
for epoch in range(300):
    idx = torch.randint(0, len(x_tr), (128,))   # মিনি-ব্যাচ
    opt.zero_grad()
    loss = nn.functional.cross_entropy(model(x_tr[idx]), y_tr[idx])
    loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    if epoch % 100 == 99:
        acc = (model(x_te).argmax(1) == y_te).float().mean().item()
        print(f"step {epoch+1}  loss={loss.item():.3f}  test_acc={acc:.3f}")
