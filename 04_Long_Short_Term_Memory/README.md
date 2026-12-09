# Long Short-Term Memory (LSTM)

LSTM was designed to improve information retention over long sequences. It maintains a hidden state \(h_t\) and a separate cell state \(c_t\).

## Full architecture

~~~mermaid
flowchart TB
 X["xₜ"] --> G["Affine projections from xₜ and hₜ₋₁"]
 HP["hₜ₋₁"] --> G
 G --> F["Forget gate σ"]
 G --> I["Input gate σ"]
 G --> CAND["Candidate tanh"]
 G --> O["Output gate σ"]
 CP["cₜ₋₁"] --> FM["fₜ × cₜ₋₁"]
 F --> FM
 I --> IM["iₜ × candidate"]
 CAND --> IM
 FM --> ADD((+))
 IM --> ADD
 ADD --> CT["Cell state cₜ"]
 CT --> TAN["tanh(cₜ)"]
 O --> HM["oₜ × tanh(cₜ)"]
 TAN --> HM
 HM --> HT["Hidden state hₜ"]
~~~

## Gate equations

\[
f_t=\sigma(W_f[x_t,h_{t-1}]+b_f),\quad
i_t=\sigma(W_i[x_t,h_{t-1}]+b_i)
\]
\[
\tilde c_t=\tanh(W_c[x_t,h_{t-1}]+b_c)
\]
\[
c_t=f_t\odot c_{t-1}+i_t\odot\tilde c_t
\]
\[
o_t=\sigma(W_o[x_t,h_{t-1}]+b_o),\quad
h_t=o_t\odot\tanh(c_t)
\]

Forget gate controls retention, input gate controls writing, candidate proposes content, and output gate controls what part of the cell state is exposed.

## Tensor dimensions

For batch \(B\), input width \(D\), hidden width \(H\):
- \(x_t:(B,D)\); \(h_{t-1},c_{t-1}:(B,H)\)
- concatenated input \([x_t,h_{t-1}]:(B,D+H)\)
- each gate and candidate: \((B,H)\)
- new cell and hidden states: \((B,H)\)

A fused projection often maps \(D+H\) to \(4H\), then splits the result into four blocks.

## How it works

1. Forget gate scales old cell memory.
2. Input gate controls the candidate write.
3. Retained memory and new content are added.
4. Output gate filters the cell state to form hidden state.

The additive cell update provides a potentially more stable gradient path, but does not guarantee perfect memory.

## Variants

| Variant | Main change |
|---|---|
| Standard LSTM | Input, forget, output gates and candidate |
| Peephole LSTM | Gates also receive cell-state information |
| Coupled input-forget | Couples input and forget gate behavior |
| Projected LSTM | Projects exposed hidden state to reduce width |

## LSTM vs GRU vs Vanilla RNN

| Feature | Vanilla RNN | LSTM | GRU |
|---|---|---|---|
| State vectors | 1 | 2 | 1 |
| Gates | 0 | 3 | 2 |
| Memory path | Implicit | Separate cell state | Gated hidden state |
| Parameter cost | Low | Often highest | Often lower than LSTM |
| Selection | Short-context baseline | Complex/long context | Compact gated baseline |

## PyTorch example

~~~python
import torch
from torch import nn

lstm = nn.LSTM(12, 64, num_layers=2, batch_first=True, dropout=0.2)
x = torch.randn(16, 30, 12)
out, (h_n, c_n) = lstm(x)
print(out.shape)  # (16, 30, 64)
print(h_n.shape)  # (2, 16, 64)
print(c_n.shape)  # (2, 16, 64)
~~~

For bidirectional LSTM, output feature width is \(2H\), and hidden/cell first dimension is \(2L\).

## Deep dives

- [Full LSTM architecture](LSTM_Architecture/README.md)
- [Cell and hidden state](Cell_State_and_Hidden_State/README.md)
- [Forget gate](Forget_Gate/README.md)
- [Input gate](Input_Gate/README.md)
- [Candidate state](Candidate_Cell_State/README.md)
- [Output gate](Output_Gate/README.md)
- [PyTorch implementation](PyTorch_Implementation/README.md)

## References

- Hochreiter & Schmidhuber (1997), Long Short-Term Memory.
- [PyTorch LSTM API](https://pytorch.org/docs/stable/generated/torch.nn.LSTM.html)
