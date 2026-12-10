"""সিকোয়েন্সিয়াল ডেটা তৈরি ও প্রস্তুতি: sliding window, padding, packing।"""
import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence, pack_padded_sequence, pad_packed_sequence

# ১) Sliding window: একটা লম্বা সিরিজ থেকে (ইনপুট, লক্ষ্য) জোড়া বানানো
series = torch.arange(10, dtype=torch.float32)  # 0,1,2,...,9
window = 4
X = torch.stack([series[i : i + window] for i in range(len(series) - window)])
y = series[window:]
print("window X:\n", X, "\nlabel y:", y)

# ২) Padding: ছোট-বড় সিকোয়েন্স সমান করা
seqs = [torch.tensor([1., 2., 3.]), torch.tensor([4., 5.]), torch.tensor([6.])]
lengths = torch.tensor([len(s) for s in seqs])
padded = pad_sequence(seqs, batch_first=True)  # ০ দিয়ে ভরা হয়
print("padded:\n", padded)

# ৩) Packing: RNN যেন padding অংশ হিসাব না করে
packed = pack_padded_sequence(padded.unsqueeze(-1), lengths, batch_first=True, enforce_sorted=False)
rnn = nn.RNN(1, 4, batch_first=True)
packed_out, h = rnn(packed)
out, _ = pad_packed_sequence(packed_out, batch_first=True)
print("output shape:", tuple(out.shape), "| শেষ হিডেন:", tuple(h.shape))
