"""GRU আর্কিটেকচার: ইনপুট → GRU (reset + update gate) → শেষ hidden → Linear।
GRU-তে আলাদা cell state নেই, শুধু hidden state — তাই LSTM-এর চেয়ে হালকা।
"""
import torch
from torch import nn

class GRUModel(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes):
        super().__init__()
        self.gru = nn.GRU(input_size, hidden_size, batch_first=True)
        self.head = nn.Linear(hidden_size, num_classes)
    def forward(self, x):
        _, h_n = self.gru(x)      # h_n: (L, B, H)
        return self.head(h_n[-1])

model = GRUModel(8, 16, 3)
print("আউটপুট:", tuple(model(torch.randn(5, 20, 8)).shape))
I, H = 8, 16
print("GRU প্যারামিটার সূত্র (৩ গেট) =", 3 * (H * I + H * H + 2 * H),
      "| আসল =", sum(p.numel() for p in model.gru.parameters()))
print("তুলনা: LSTM (৪ গেট) =", 4 * (H * I + H * H + 2 * H))
