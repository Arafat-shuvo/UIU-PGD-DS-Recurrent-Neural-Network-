"""Stacked RNN — হাতে লেয়ার স্ট্যাক করা (nn.ModuleList), যাতে প্রতিটি লেয়ারের আউটপুট দেখা যায়।"""
import torch
from torch import nn

class StackedRNN(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers):
        super().__init__()
        sizes = [input_size] + [hidden_size] * num_layers
        self.layers = nn.ModuleList(
            [nn.RNN(sizes[i], sizes[i + 1], batch_first=True) for i in range(num_layers)]
        )
    def forward(self, x):
        for i, layer in enumerate(self.layers):
            x, _ = layer(x)          # এক লেয়ারের আউটপুট পরের লেয়ারের ইনপুট
            print(f"  লেয়ার {i+1} আউটপুট shape: {tuple(x.shape)}")
        return x

torch.manual_seed(0)
model = StackedRNN(input_size=5, hidden_size=8, num_layers=3)
out = model(torch.randn(2, 10, 5))

# nn.RNN(num_layers=3)-এর সাথে প্যারামিটার সংখ্যা মেলে কিনা
builtin = nn.RNN(5, 8, num_layers=3, batch_first=True)
print("প্যারামিটার (হাতে স্ট্যাক):", sum(p.numel() for p in model.parameters()),
      "| বিল্ট-ইন:", sum(p.numel() for p in builtin.parameters()))
