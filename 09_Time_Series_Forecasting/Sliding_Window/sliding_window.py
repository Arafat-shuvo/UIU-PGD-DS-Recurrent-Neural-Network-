"""Sliding Window — টাইম সিরিজকে (ইনপুট উইন্ডো, লক্ষ্য) জোড়ায় ভাঙা।
নিয়ম: ক্রম ভাঙা যাবে না (shuffle নয়), আর scaler শুধু train অংশে fit হবে (ভবিষ্যৎ লিকেজ রোধে)।
"""
import torch

def make_windows(series, window, horizon=1):
    """series: (N, F) → X: (n, window, F), y: (n, horizon, F)"""
    X, y = [], []
    for i in range(len(series) - window - horizon + 1):
        X.append(series[i : i + window])                       # অতীতের window ধাপ
        y.append(series[i + window : i + window + horizon])    # পরের horizon ধাপ
    return torch.stack(X), torch.stack(y)

t = torch.arange(100, dtype=torch.float32)
series = torch.sin(t / 5).unsqueeze(1)                         # (100, 1)

split = int(len(series) * 0.8)                                 # সময়ের ক্রমে ৮০/২০ ভাগ
train, test = series[:split], series[split:]
mean, std = train.mean(), train.std()                          # শুধু train থেকে পরিসংখ্যান
train, test = (train - mean) / std, (test - mean) / std

X, y = make_windows(train, window=10, horizon=1)
print("X shape:", tuple(X.shape), "| y shape:", tuple(y.shape))
print("প্রথম উইন্ডোর শেষ মান → লক্ষ্য:", X[0, -1].item(), "→", y[0, 0].item())
