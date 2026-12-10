"""Gradient Clipping — গ্রেডিয়েন্টের মোট norm একটি সীমার মধ্যে রাখা, যাতে ট্রেনিং বিস্ফোরিত না হয়।
পরীক্ষা: ReLU-RNN (বিস্ফোরণপ্রবণ), বড় learning rate — clipping ছাড়া ও সহ।
"""
import torch
from torch import nn

x = torch.randn(256, 50, 2)
y = x[:, :, 0].sum(1, keepdim=True)

def run(clip):
    torch.manual_seed(0)
    rnn, fc = nn.RNN(2, 32, nonlinearity="relu", batch_first=True), nn.Linear(32, 1)
    with torch.no_grad():
        rnn.weight_hh_l0.copy_(torch.eye(32) * 1.2)     # বড় recurrent weight → বিস্ফোরণের ঝুঁকি
    params = list(rnn.parameters()) + list(fc.parameters())
    opt = torch.optim.SGD(params, lr=0.01)
    for step in range(100):
        opt.zero_grad()
        loss = nn.functional.mse_loss(fc(rnn(x)[1][-1]), y)
        loss.backward()
        norm = torch.sqrt(sum(p.grad.pow(2).sum() for p in params))   # মোট গ্রেডিয়েন্ট norm
        if clip:
            nn.utils.clip_grad_norm_(params, max_norm=1.0)
        opt.step()
        if not torch.isfinite(loss):
            return f"step {step}-এ loss = NaN/inf (গ্রেডিয়েন্ট norm {norm:.1e})"
    return f"শেষ loss = {loss.item():.3f}"

print("clipping ছাড়া:", run(False))
print("clipping সহ  :", run(True))
