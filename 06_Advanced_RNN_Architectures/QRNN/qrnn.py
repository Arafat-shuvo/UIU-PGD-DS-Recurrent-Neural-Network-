"""QRNN (Quasi-Recurrent NN) — convolution দিয়ে সব সময়-ধাপের gate একসাথে বের করা (সমান্তরাল),
শুধু হালকা 'fo-pooling' ক্রমানুসারে চলে।
z = tanh(Conv(x)), f = σ(Conv(x)), o = σ(Conv(x))
c_t = f_t ⊙ c_(t-1) + (1 - f_t) ⊙ z_t,   h_t = o_t ⊙ c_t
"""
import torch
from torch import nn
import torch.nn.functional as F

class QRNNLayer(nn.Module):
    def __init__(self, input_size, hidden_size, kernel=2):
        super().__init__()
        self.kernel, self.hidden = kernel, hidden_size
        self.conv = nn.Conv1d(input_size, 3 * hidden_size, kernel)
    def forward(self, x):                              # x: (B, T, I)
        x = F.pad(x.transpose(1, 2), (self.kernel - 1, 0))  # বাঁ দিকে padding → ভবিষ্যৎ দেখে না (causal)
        z, f, o = self.conv(x).chunk(3, dim=1)          # একসাথে সব ধাপ
        z, f, o = torch.tanh(z), torch.sigmoid(f), torch.sigmoid(o)
        c = torch.zeros_like(z[:, :, 0])
        hs = []
        for t in range(z.size(2)):                      # fo-pooling: শুধু এই লুপটি ক্রমানুসারে চলে
            c = f[:, :, t] * c + (1 - f[:, :, t]) * z[:, :, t]
            hs.append(o[:, :, t] * c)
        return torch.stack(hs, dim=1)                   # (B, T, H)

torch.manual_seed(0)
layer, fc = QRNNLayer(2, 16), nn.Linear(16, 2)
x = torch.randn(1500, 20, 2)
y = (x[:, :, 0].sum(1) > 0).long()
params = list(layer.parameters()) + list(fc.parameters())
opt = torch.optim.Adam(params, lr=1e-2)
for _ in range(250):
    opt.zero_grad()
    nn.functional.cross_entropy(fc(layer(x[:1200])[:, -1]), y[:1200]).backward()
    opt.step()
print("QRNN test_acc:", (fc(layer(x[1200:])[:, -1]).argmax(1) == y[1200:]).float().mean().item())
