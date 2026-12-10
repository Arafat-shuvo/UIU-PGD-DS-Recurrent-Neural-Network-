"""Backpropagation — ২-লেয়ার নেটওয়ার্কে হাতে গ্রেডিয়েন্ট বের করে autograd-এর সাথে মিলানো।"""
import torch

torch.manual_seed(0)
x = torch.randn(5, 3)
y = torch.randn(5, 1)
W1 = torch.randn(3, 4, requires_grad=True); b1 = torch.zeros(4, requires_grad=True)
W2 = torch.randn(4, 1, requires_grad=True); b2 = torch.zeros(1, requires_grad=True)

# Forward
z1 = x @ W1 + b1
a1 = torch.tanh(z1)
out = a1 @ W2 + b2
loss = ((out - y) ** 2).mean()

# autograd দিয়ে গ্রেডিয়েন্ট
loss.backward()

# হাতে Backward (chain rule): পেছন থেকে সামনে
with torch.no_grad():
    d_out = 2 * (out - y) / out.numel()   # dL/d_out
    dW2 = a1.T @ d_out                    # dL/dW2
    db2 = d_out.sum(0)
    d_a1 = d_out @ W2.T                   # পেছনের লেয়ারে পাঠাই
    d_z1 = d_a1 * (1 - a1 ** 2)           # tanh-এর derivative
    dW1 = x.T @ d_z1
    db1 = d_z1.sum(0)

print("dW1 মেলে?", torch.allclose(dW1, W1.grad, atol=1e-6))
print("dW2 মেলে?", torch.allclose(dW2, W2.grad, atol=1e-6))
