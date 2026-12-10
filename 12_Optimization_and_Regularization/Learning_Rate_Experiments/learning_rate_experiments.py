"""Learning Rate পরীক্ষা — ১) বিভিন্ন lr-এ ট্রেনিং ২) StepLR scheduler দিয়ে lr ধীরে কমানো।"""
import torch
from torch import nn

x = torch.randn(1000, 15, 2)
y = (x[:, :, 0].sum(1) > 0).long()

def train(lr, scheduler=False):
    torch.manual_seed(0)
    gru, fc = nn.GRU(2, 24, batch_first=True), nn.Linear(24, 2)
    params = list(gru.parameters()) + list(fc.parameters())
    opt = torch.optim.Adam(params, lr=lr)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=30, gamma=0.3) if scheduler else None
    for _ in range(90):
        opt.zero_grad()
        loss = nn.functional.cross_entropy(fc(gru(x[:800])[1][-1]), y[:800])
        loss.backward(); opt.step()
        if sched: sched.step()                    # প্রতি ৩০ ধাপে lr × ০.৩
    acc = (fc(gru(x[800:])[1][-1]).argmax(1) == y[800:]).float().mean().item()
    return loss.item(), acc

for lr in (1e-4, 1e-3, 1e-2, 1e-1):
    loss, acc = train(lr)
    print(f"lr={lr:<7} train loss={loss:.3f}  test acc={acc:.3f}")
loss, acc = train(1e-1, scheduler=True)
print(f"lr=0.1 + StepLR  train loss={loss:.3f}  test acc={acc:.3f}")
