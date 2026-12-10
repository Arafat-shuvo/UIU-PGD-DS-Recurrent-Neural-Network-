"""BPTT — সময়ের মধ্য দিয়ে ব্যাকপ্রপাগেশন। হাতে বের করে autograd-এর সাথে মিলানো,
এবং শেষে Truncated BPTT দেখানো।
"""
import torch

torch.manual_seed(0)
T, B, I, H = 5, 2, 3, 4
x = torch.randn(T, B, I)
Wxh = (torch.randn(I, H) * 0.5).requires_grad_()
Whh = (torch.randn(H, H) * 0.5).requires_grad_()
bh = torch.zeros(H, requires_grad=True)

# Forward: সব hidden জমা রাখি (backward-এ লাগবে)
hs = [torch.zeros(B, H)]
for t in range(T):
    hs.append(torch.tanh(x[t] @ Wxh + hs[-1] @ Whh + bh))
loss = 0.5 * (hs[-1] ** 2).sum()
loss.backward()  # autograd-এর উত্তর

# হাতে BPTT
with torch.no_grad():
    dWxh, dWhh, dbh = torch.zeros_like(Wxh), torch.zeros_like(Whh), torch.zeros_like(bh)
    dh = hs[-1].clone()                          # dL/dh_T
    for t in reversed(range(T)):                 # শেষ ধাপ থেকে প্রথম ধাপে
        da = dh * (1 - hs[t + 1] ** 2)           # tanh পেরিয়ে
        dWxh += x[t].T @ da
        dWhh += hs[t].T @ da
        dbh += da.sum(0)
        dh = da @ Whh.T                          # আগের সময়-ধাপে গ্রেডিয়েন্ট পাঠাই

print("Wxh মেলে?", torch.allclose(dWxh, Wxh.grad, atol=1e-5))
print("Whh মেলে?", torch.allclose(dWhh, Whh.grad, atol=1e-5))

# Truncated BPTT: লম্বা সিকোয়েন্সে প্রতি k ধাপ পরপর গ্রেডিয়েন্টের সংযোগ কেটে দেওয়া
k = 2
h = torch.zeros(B, H)
for t in range(T):
    h = torch.tanh(x[t] @ Wxh + h @ Whh + bh)
    if (t + 1) % k == 0:
        h = h.detach()  # এখান থেকে পেছনে আর গ্রেডিয়েন্ট যাবে না
print("Truncated BPTT প্রস্তুত (detach প্রতি", k, "ধাপে)")
