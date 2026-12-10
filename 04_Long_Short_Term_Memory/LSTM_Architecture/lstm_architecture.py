"""LSTM আর্কিটেকচার: ইনপুট → LSTM (গেটসহ) → শেষ hidden → Linear head।"""
import torch
from torch import nn

class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes, num_layers=1):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.head = nn.Linear(hidden_size, num_classes)
    def forward(self, x):                     # x: (B, T, I)
        out, (h_n, c_n) = self.lstm(x)        # out: (B,T,H), h_n/c_n: (L,B,H)
        return self.head(h_n[-1])             # শেষ লেয়ারের শেষ hidden

model = LSTMModel(8, 16, 3)
x = torch.randn(5, 20, 8)
print("আউটপুট:", tuple(model(x).shape))
# LSTM-এর প্যারামিটার = 4 গেট × (H*I + H*H + 2H)
I, H = 8, 16
print("LSTM প্যারামিটার সূত্র =", 4 * (H * I + H * H + 2 * H),
      "| আসল =", sum(p.numel() for p in model.lstm.parameters()))
