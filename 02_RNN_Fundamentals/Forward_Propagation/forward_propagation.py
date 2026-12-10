"""Forward Propagation — RNN-এ সামনের দিকে হিসাব ধাপে ধাপে।
h_t = tanh(x_t W_xh + h_(t-1) W_hh + b_h),   y_t = h_t W_hy + b_y
"""
import torch

torch.manual_seed(0)
T, I, H, O = 4, 2, 3, 1  # সময়-ধাপ, ইনপুট, হিডেন, আউটপুট সাইজ

# প্যারামিটার (সব সময়-ধাপে একই weight শেয়ার হয়)
W_xh = torch.randn(I, H) * 0.5
W_hh = torch.randn(H, H) * 0.5
b_h = torch.zeros(H)
W_hy = torch.randn(H, O)
b_y = torch.zeros(O)

x = torch.randn(T, I)  # একটিমাত্র সিকোয়েন্স
h = torch.zeros(H)     # h0

for t in range(T):
    a = x[t] @ W_xh + h @ W_hh + b_h  # ১) প্রি-অ্যাক্টিভেশন
    h = torch.tanh(a)                 # ২) নতুন hidden state
    y = h @ W_hy + b_y                # ৩) এই ধাপের আউটপুট
    print(f"t={t}  h={h.numpy().round(3)}  y={y.item():.3f}")
