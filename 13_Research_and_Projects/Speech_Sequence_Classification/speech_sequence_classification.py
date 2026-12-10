"""প্রজেক্ট: Speech Sequence Classification (কৃত্রিম MFCC-ধরনের ফ্রেম)।
প্রতিটি 'উচ্চারণ' = ৪০ ফ্রেম × ১৩ ফিচার; ৩টি 'শব্দ'-ক্লাস আলাদা সময়ে সক্রিয় ফিচার-গুচ্ছ দিয়ে তৈরি।
মডেল: Bidirectional LSTM + attention pooling (কোন ফ্রেম গুরুত্বপূর্ণ তা শেখে)।
আসল ডেটার ক্ষেত্রে torchaudio দিয়ে MFCC বের করে একই মডেল ব্যবহার করা যাবে।
"""
import torch
from torch import nn

torch.manual_seed(0)
T, F = 40, 13
def make(n):
    y = torch.randint(0, 3, (n,))
    x = 0.5 * torch.randn(n, T, F)
    for i in range(n):
        start = torch.randint(5, 20, (1,)).item()                 # শব্দ কোথা থেকে শুরু হবে — এলোমেলো
        x[i, start : start + 15, y[i] * 4 : y[i] * 4 + 4] += 1.5  # ক্লাসভেদে আলাদা ফিচার-গুচ্ছ সক্রিয়
    return x, y

x_tr, y_tr = make(1200); x_te, y_te = make(300)

class SpeechNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(F, 32, batch_first=True, bidirectional=True)
        self.att = nn.Linear(64, 1)                              # প্রতি ফ্রেমের গুরুত্ব-স্কোর
        self.fc = nn.Linear(64, 3)
    def forward(self, x):
        out, _ = self.lstm(x)                                    # (B, T, 64)
        w = torch.softmax(self.att(out), dim=1)                  # ফ্রেমের ওজন (যোগফল ১)
        return self.fc((w * out).sum(1))                         # ওজনযুক্ত গড় → ক্লাস

m = SpeechNet(); opt = torch.optim.Adam(m.parameters(), lr=1e-2)
for epoch in range(60):
    opt.zero_grad(); nn.functional.cross_entropy(m(x_tr), y_tr).backward()
    nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
print("test accuracy:", (m(x_te).argmax(1) == y_te).float().mean().item())
