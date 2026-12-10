"""Vanilla RNN একদম শুরু থেকে (from scratch) — nn.RNN ছাড়া, হাতে লেখা forward ও BPTT,
হাতে SGD আপডেট। (NumPy-র মতোই কাজ, কিন্তু PyTorch tensor ব্যবহার করে; autograd বন্ধ।)
কাজ: সিকোয়েন্সের যোগফল অনুমান করা (regression)।
"""
import torch

torch.manual_seed(0)
T, B, I, H = 8, 64, 1, 16
x = torch.randn(B, T, I)
y = x.sum((1, 2)).unsqueeze(1)           # লক্ষ্য: মোট যোগফল

# প্যারামিটার (autograd ছাড়া — requires_grad নেই)
Wxh = torch.randn(I, H) * 0.3
Whh = torch.randn(H, H) * 0.1
bh = torch.zeros(H)
Why = torch.randn(H, 1) * 0.3
by = torch.zeros(1)
lr = 0.05

for epoch in range(301):
    # ---------- Forward ----------
    hs = [torch.zeros(B, H)]
    for t in range(T):
        hs.append(torch.tanh(x[:, t] @ Wxh + hs[-1] @ Whh + bh))
    pred = hs[-1] @ Why + by
    loss = ((pred - y) ** 2).mean()

    # ---------- Backward (BPTT) ----------
    d_pred = 2 * (pred - y) / pred.numel()
    dWhy = hs[-1].T @ d_pred
    dby = d_pred.sum(0)
    dh = d_pred @ Why.T                           # শেষ hidden-এ গ্রেডিয়েন্ট
    dWxh, dWhh, dbh = torch.zeros_like(Wxh), torch.zeros_like(Whh), torch.zeros_like(bh)
    for t in reversed(range(T)):
        da = dh * (1 - hs[t + 1] ** 2)
        dWxh += x[:, t].T @ da
        dWhh += hs[t].T @ da
        dbh += da.sum(0)
        dh = da @ Whh.T
    # গ্রেডিয়েন্ট ক্লিপিং (বিস্ফোরণ ঠেকাতে)
    for g in (dWxh, dWhh, dbh, dWhy, dby):
        g.clamp_(-1, 1)

    # ---------- SGD আপডেট ----------
    Wxh -= lr * dWxh; Whh -= lr * dWhh; bh -= lr * dbh
    Why -= lr * dWhy; by -= lr * dby
    if epoch % 100 == 0:
        print(f"epoch {epoch:3d}  loss = {loss.item():.4f}")
