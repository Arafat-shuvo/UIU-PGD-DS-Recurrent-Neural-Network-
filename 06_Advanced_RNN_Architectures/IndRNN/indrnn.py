"""IndRNN (Independent RNN) — প্রতিটি নিউরন শুধু নিজের আগের মান দেখে।
সূত্র: h_t = relu(W x_t + u ⊙ h_(t-1) + b)  (u একটি ভেক্টর, W_hh ম্যাট্রিক্স নেই)
সুবিধা: গ্রেডিয়েন্ট নিয়ন্ত্রণ সহজ, নিউরনগুলো আলাদা করে বিশ্লেষণযোগ্য।
"""
import torch
from torch import nn

class IndRNNCell(nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.W = nn.Linear(input_size, hidden_size)
        self.u = nn.Parameter(torch.ones(hidden_size) * 0.9)  # recurrent weight (ভেক্টর)
    def forward(self, x_t, h):
        return torch.relu(self.W(x_t) + self.u * h)           # ⊙ = উপাদান-ভিত্তিক গুণ

class IndRNN(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes):
        super().__init__()
        self.hidden_size = hidden_size
        self.cell = IndRNNCell(input_size, hidden_size)
        self.fc = nn.Linear(hidden_size, num_classes)
    def forward(self, x):
        h = x.new_zeros(x.size(0), self.hidden_size)
        for t in range(x.size(1)):
            h = self.cell(x[:, t], h)
        return self.fc(h)

torch.manual_seed(0)
x = torch.randn(1500, 20, 2)
y = (x[:, :, 0].sum(1) > 0).long()
m = IndRNN(2, 16, 2)
opt = torch.optim.Adam(m.parameters(), lr=1e-2)
for _ in range(100):
    opt.zero_grad()
    nn.functional.cross_entropy(m(x[:1200]), y[:1200]).backward()
    opt.step()
    with torch.no_grad():
        m.cell.u.clamp_(-1, 1)   # প্রতি আপডেটের পর |u| ≤ 1 রাখলে গ্রেডিয়েন্ট বিস্ফোরিত হয় না
print("IndRNN test_acc:", (m(x[1200:]).argmax(1) == y[1200:]).float().mean().item())
print("recurrent weight u (প্রথম ৫টি):", m.cell.u[:5].detach().numpy().round(3))
