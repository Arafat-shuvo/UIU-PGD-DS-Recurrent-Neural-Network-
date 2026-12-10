"""Multivariate Forecasting — একাধিক ফিচার ইনপুট, একটি লক্ষ্য।
এখানে ৩টি ফিচার: লক্ষ্য-সিরিজ, একটি সহায়ক (লক্ষ্যের ২ ধাপ এগিয়ে থাকা) সংকেত, এবং noise।
"""
import torch
from torch import nn

torch.manual_seed(0)
N = 1000
# AR(1) প্রক্রিয়া: z_t = 0.9 z_(t-1) + noise — নতুন noise আগে থেকে অনুমান করা যায় না
z = torch.zeros(N + 2)
for i in range(1, N + 2):
    z[i] = 0.9 * z[i - 1] + torch.randn(1)
target = z[:N]                                              # লক্ষ্য-সিরিজ
helper = z[2 : N + 2] + 0.05 * torch.randn(N)               # ২ ধাপ এগিয়ে থাকা সংকেত (leading indicator)
noise = torch.randn(N)                                      # অদরকারি ফিচার
data = torch.stack([target, helper, noise], 1)              # (N, 3)

split = 800
mu, sd = data[:split].mean(0), data[:split].std(0)          # প্রতিটি ফিচারের আলাদা scaler (শুধু train)
data = (data - mu) / sd

W = 15
X = torch.stack([data[i : i + W] for i in range(N - W)])    # (n, W, 3)
y = data[W:, 0:1]                                           # লক্ষ্য = প্রথম ফিচারের পরের মান
X_tr, y_tr, X_te, y_te = X[: split - W], y[: split - W], X[split - W :], y[split - W :]

class Model(nn.Module):
    def __init__(self, n_features):
        super().__init__()
        self.lstm = nn.LSTM(n_features, 32, batch_first=True)
        self.fc = nn.Linear(32, 1)
    def forward(self, x):
        return self.fc(self.lstm(x)[1][0][-1])

for name, cols in [("শুধু লক্ষ্য-ফিচার", [0]), ("সব ফিচার", [0, 1, 2])]:
    torch.manual_seed(0)
    m = Model(len(cols)); opt = torch.optim.Adam(m.parameters(), lr=5e-3)
    for _ in range(200):
        opt.zero_grad()
        nn.functional.mse_loss(m(X_tr[:, :, cols]), y_tr).backward()
        opt.step()
    with torch.no_grad():
        print(f"{name:18s} test MSE = {nn.functional.mse_loss(m(X_te[:, :, cols]), y_te).item():.4f}")
