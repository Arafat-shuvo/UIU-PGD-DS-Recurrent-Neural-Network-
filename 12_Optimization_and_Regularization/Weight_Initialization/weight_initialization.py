"""Weight Initialization — W_hh কীভাবে শুরু করা হবে তা গ্রেডিয়েন্ট প্রবাহ ও শেখার গতি বদলে দেয়।
তুলনা: (ক) খুব ছোট  (খ) খুব বড়  (গ) orthogonal  (ঘ) identity-এর কাছাকাছি।
"""
import torch
from torch import nn

x = torch.randn(256, 40, 2)
y = (x[:, :, 0].sum(1) > 0).long()

def init(rnn, kind):
    with torch.no_grad():
        W = rnn.weight_hh_l0
        if kind == "ছোট (০.০১×)":      W.normal_(0, 1).mul_(0.01)
        elif kind == "বড় (০.৬×)":        W.normal_(0, 1).mul_(0.6)   # spectral radius ≈ ৩.৪ — অস্থির
        elif kind == "orthogonal":    nn.init.orthogonal_(W)           # সব singular value = 1
        elif kind == "identity":      W.copy_(torch.eye(W.size(0)))    # শুরুতে স্মৃতি অক্ষুণ্ণ

for kind in ["ছোট (০.০১×)", "বড় (০.৬×)", "orthogonal", "identity"]:
    torch.manual_seed(0)
    rnn, fc = nn.RNN(2, 32, batch_first=True), nn.Linear(32, 2)   # tanh RNN
    init(rnn, kind)
    # শুরুতে প্রথম ধাপের গ্রেডিয়েন্ট কত বড়?
    xs = x[:64].clone().requires_grad_()
    nn.functional.cross_entropy(fc(rnn(xs)[1][-1]), y[:64]).backward()
    g0 = xs.grad[:, 0].norm().item()      # যত বড়, শুরুর ধাপের তথ্য তত পৌঁছাচ্ছে
    params = list(rnn.parameters()) + list(fc.parameters())
    opt = torch.optim.Adam(params, lr=3e-3)
    for _ in range(100):
        opt.zero_grad()
        loss = nn.functional.cross_entropy(fc(rnn(x[:200])[1][-1]), y[:200]); loss.backward()
        nn.utils.clip_grad_norm_(params, 1.0); opt.step()
    print(f"{kind:14s} প্রথম-ধাপ গ্রেডিয়েন্ট={g0:9.2e}  ১০০ ধাপ পর loss={loss.item():.3f}")
