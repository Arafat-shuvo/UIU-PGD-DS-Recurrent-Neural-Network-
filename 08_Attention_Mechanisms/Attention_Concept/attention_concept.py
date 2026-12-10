"""Attention-এর মূল ধারণা: query দিয়ে সব key-এর সাথে মিল (score) মেপে softmax করে ওজন বের করা,
তারপর value-গুলোর ওজনযুক্ত গড় = context।
score_i = q · k_i,   α = softmax(score),   context = Σ α_i v_i
"""
import torch

torch.manual_seed(0)
T, d = 5, 4
keys = torch.nn.functional.normalize(torch.randn(T, d), dim=1)  # Encoder-এর আউটপুট (সমান দৈর্ঘ্যে আনা, key = value)
values = keys
query = 3 * keys[2]   # query ইচ্ছা করে ৩য় ধাপের কাছাকাছি (বড় মানে) রাখলাম

scores = keys @ query / d ** 0.5         # dot-product score (scale করে)
alpha = torch.softmax(scores, dim=0)     # ওজন; যোগফল ১
context = alpha @ values                 # ওজনযুক্ত গড়

print("attention ওজন:", alpha.numpy().round(3), "| যোগফল =", alpha.sum().item())
print("সবচেয়ে বেশি মনোযোগ ধাপ:", alpha.argmax().item(), "(প্রত্যাশিত: 2)")
print("context shape:", tuple(context.shape))
