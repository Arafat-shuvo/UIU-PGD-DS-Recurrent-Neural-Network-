"""Vanilla RNN-এর আর্কিটেকচার — নিজে নিজে সেল-লুপ দিয়ে বানানো মডেল ক্লাস।
গঠন: ইনপুট → (RNN সেল × T ধাপ) → শেষ hidden → Linear head → আউটপুট
"""
import torch
from torch import nn

class VanillaRNN(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes):
        super().__init__()
        self.hidden_size = hidden_size
        self.cell = nn.RNNCell(input_size, hidden_size)  # একটি সময়-ধাপের হিসাব
        self.head = nn.Linear(hidden_size, num_classes)  # শেষে ক্লাস-স্কোর

    def forward(self, x):                  # x: (B, T, I)
        B, T, _ = x.shape
        h = x.new_zeros(B, self.hidden_size)  # h0 = 0
        for t in range(T):                 # একই cell বারবার (weight শেয়ার)
            h = self.cell(x[:, t], h)
        return self.head(h)                # (B, ক্লাস)

model = VanillaRNN(input_size=12, hidden_size=32, num_classes=4)
x = torch.randn(16, 25, 12)
print("আউটপুট shape:", tuple(model(x).shape))
print("মোট প্যারামিটার:", sum(p.numel() for p in model.parameters()))
for name, p in model.named_parameters():
    print(f"  {name:20s} {tuple(p.shape)}")
