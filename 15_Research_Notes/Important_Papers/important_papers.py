"""গুরুত্বপূর্ণ পেপারের মূল ধারণা — সংখ্যা দিয়ে ছোট প্রমাণ।
১) LSTM (Hochreiter & Schmidhuber, 1997): cell state-এ forget≈১ হলে গ্রেডিয়েন্ট প্রায় অক্ষুণ্ণ ('constant error carousel')
২) Pascanu et al. (2013): gradient norm clipping — norm বেশি হলে গ্রেডিয়েন্ট ছোট করা
৩) Bahdanau et al. (2014): attention — প্রতি ধাপে ইনপুটের ওজনযুক্ত গড়
(সূত্র-তালিকা ও ডিটেইল: ../Further_Readings/further_readings.py)
"""
import torch

# ১) Constant Error Carousel: dc_T/dc_0 = ∏ f_t
for f in (0.9, 0.99, 1.0):
    print(f"forget={f}: ১০০ ধাপ পরে dc_T/dc_0 = {f ** 100:.4f}")

# ২) Gradient norm clipping: g ← g · threshold / ‖g‖  (যদি ‖g‖ > threshold)
g = torch.tensor([30.0, 40.0])                            # norm = 50
threshold = 5.0
g_clipped = g * threshold / g.norm() if g.norm() > threshold else g
print("clip-এর আগে norm =", g.norm().item(), "→ পরে =", g_clipped.norm().item(), "(দিক একই:", (g_clipped / g_clipped.norm()).tolist(), ")")

# ৩) Attention: context = Σ α_i h_i
h = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
alpha = torch.softmax(torch.tensor([2.0, 0.0, 1.0]), 0)
print("attention ওজন:", alpha.numpy().round(3), "→ context:", (alpha @ h).numpy().round(3))
