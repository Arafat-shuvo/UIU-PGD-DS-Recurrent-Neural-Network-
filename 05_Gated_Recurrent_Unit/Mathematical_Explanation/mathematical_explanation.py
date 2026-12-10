"""GRU-এর গণিত যাচাই: ১) আপডেট সূত্রটি একটি 'interpolation' ২) z=1 হলে h অপরিবর্তিত, z=0 হলে h=candidate।"""
import torch

torch.manual_seed(0)
h_prev = torch.randn(1, 4)
n = torch.tanh(torch.randn(1, 4))      # একটি candidate

def update(z):
    return (1 - z) * n + z * h_prev    # h_t = (1-z)*n + z*h_(t-1)

print("z=1 হলে h_t == h_(t-1) ?", torch.allclose(update(torch.ones(1, 4)), h_prev))
print("z=0 হলে h_t == candidate ?", torch.allclose(update(torch.zeros(1, 4)), n))
z = torch.full((1, 4), 0.3)
mix = update(z)
print("z=0.3 হলে মিশ্রণ:", mix.numpy().round(3))
# গ্রেডিয়েন্ট প্রবাহ: dh_t/dh_(t-1) এ সরাসরি z পদ আছে — তাই z≈1 হলে গ্রেডিয়েন্ট ক্ষয় হয় না
h = h_prev.clone().requires_grad_()
(0.99 * h + 0.01 * n).sum().backward()
print("z=0.99 হলে ∂h_t/∂h_(t-1) ≈", h.grad.mean().item())
