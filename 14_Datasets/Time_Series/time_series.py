"""Time Series ডেটাসেট প্রস্তুতি — PyTorch Dataset + DataLoader।
ফাংশন: কৃত্রিম ডেটা বানানো, temporal train/val/test split, scaler (শুধু train), উইন্ডো-ডেটাসেট।
আসল CSV ব্যবহার করতে: pandas দিয়ে লোড করে `load_csv` ফাংশন দেখুন।
"""
import math
import torch
from torch.utils.data import Dataset, DataLoader

def synthetic_series(n=1000, seed=0):
    g = torch.Generator().manual_seed(seed)
    t = torch.arange(n).float()
    return (torch.sin(2 * math.pi * t / 50) + 0.1 * torch.randn(n, generator=g)).unsqueeze(1)

def load_csv(path, columns):
    """আসল ডেটার জন্য: CSV থেকে নির্বাচিত কলাম টেনসরে।"""
    import pandas as pd
    return torch.tensor(pd.read_csv(path)[columns].values, dtype=torch.float32)

def temporal_split(series, train=0.7, val=0.15):
    n = len(series); a, b = int(n * train), int(n * (train + val))
    return series[:a], series[a:b], series[b:]            # ক্রম অক্ষুণ্ণ — কোনো shuffle নয়

class WindowDataset(Dataset):
    def __init__(self, series, window, horizon=1):
        self.s, self.w, self.h = series, window, horizon
    def __len__(self):
        return len(self.s) - self.w - self.h + 1
    def __getitem__(self, i):
        return self.s[i : i + self.w], self.s[i + self.w : i + self.w + self.h, 0]

series = synthetic_series()
train, val, test = temporal_split(series)
mu, sd = train.mean(0), train.std(0)                      # শুধু train থেকে পরিসংখ্যান
train, val, test = [(s - mu) / sd for s in (train, val, test)]

loader = DataLoader(WindowDataset(train, window=30), batch_size=32, shuffle=True)  # উইন্ডোগুলো shuffle করা চলে
x, y = next(iter(loader))
print("train/val/test দৈর্ঘ্য:", len(train), len(val), len(test))
print("ব্যাচ x:", tuple(x.shape), "| y:", tuple(y.shape))
