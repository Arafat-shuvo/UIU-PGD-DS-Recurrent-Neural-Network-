# Gated Recurrent Unit (GRU)

GRU uses a reset gate and an update gate to control information flow through one hidden state. Unlike LSTM, it does not keep a separate cell state.

## Architecture

~~~mermaid
flowchart TB
 X["xₜ"] --> P["Input and recurrent projections"]
 HP["hₜ₋₁"] --> P
 P --> R["Reset gate rₜ"]
 P --> Z["Update gate zₜ"]
 R --> C["Candidate computation"]
 HP --> C
 P --> C
 C --> M["Blend candidate and previous state"]
 Z --> M
 HP --> M
 M --> H["New hidden state hₜ"]
~~~

## Equations used in this repository

\[
r_t=\sigma(W_rx_t+U_rh_{t-1}+b_r)
\]
\[
z_t=\sigma(W_zx_t+U_zh_{t-1}+b_z)
\]
\[
\tilde h_t=\tanh(W_hx_t+U_h(r_t\odot h_{t-1})+b_h)
\]
\[
h_t=(1-z_t)\odot h_{t-1}+z_t\odot\tilde h_t
\]

**Convention warning:** Some papers/frameworks define update gate as the old-state retention amount, giving \(h_t=z_t\odot h_{t-1}+(1-z_t)\odot\tilde h_t\). Always verify the implementation before interpreting gate values.

## Gate roles

- Reset gate controls previous-state contribution to candidate generation.
- Update gate controls interpolation between old state and candidate under the convention above.
- Candidate proposes new hidden content.

## Shapes

For batch \(B\), input \(D\), hidden \(H\): \(x_t:(B,D)\); \(h,r,z,\tilde h:(B,H)\). Input projections map \(D\to H\); recurrent projections map \(H\to H\).

## GRU vs LSTM vs Vanilla RNN

| Feature | Vanilla RNN | GRU | LSTM |
|---|---|---|---|
| State | Hidden | Hidden | Hidden + cell |
| Gates | None | Reset + update | Input + forget + output |
| Memory control | Implicit | Direct gated blend | Additive cell path |
| Parameter cost | Usually lowest | Often middle | Often highest |
| Selection | Baseline | Efficient gated model | More explicit memory control |

No architecture is universally best. Compare under the same split, preprocessing, tuning budget and compute constraints.

## PyTorch example

~~~python
import torch
from torch import nn

gru = nn.GRU(12, 64, num_layers=2, batch_first=True)
x = torch.randn(16, 30, 12)
out, h_n = gru(x)
print(out.shape)  # (16, 30, 64)
print(h_n.shape)  # (2, 16, 64)
~~~

## Deep dives

- [GRU cell architecture](GRU_Architecture/README.md)
- [Mathematical explanation](Mathematical_Explanation/README.md)
- [Reset gate](Reset_Gate/README.md)
- [Update gate](Update_Gate/README.md)
- [PyTorch implementation](PyTorch_Implementation/README.md)

## References

- Cho et al. (2014), Learning Phrase Representations using RNN Encoder–Decoder.
- [PyTorch GRU API](https://pytorch.org/docs/stable/generated/torch.nn.GRU.html)
