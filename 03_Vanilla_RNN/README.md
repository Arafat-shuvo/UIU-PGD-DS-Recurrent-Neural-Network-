# Vanilla Recurrent Neural Network

A Vanilla RNN processes a sequence one time step at a time and reuses the same parameters at every step. Its hidden state is a learned summary of the sequence history.

## Architecture

~~~mermaid
flowchart LR
 X1["x₁"] --> H1["tanh cell"]
 H0["h₀"] --> H1
 H1 --> H2["tanh cell"]
 X2["x₂"] --> H2
 H2 --> H3["tanh cell"]
 X3["x₃"] --> H3
 H1 -. "h₁" .-> H2
 H2 -. "h₂" .-> H3
 H3 --> Y["Output head"]
~~~

## Mathematical formulation

\[
a_t=x_tW_{ih}^{T}+h_{t-1}W_{hh}^{T}+b_{ih}+b_{hh}
\]
\[
h_t=\tanh(a_t),\qquad y_t=W_oh_t+b_o
\]

For batch size \(B\), input width \(D\), hidden width \(H\), sequence length \(T\):

| Tensor | Shape |
|---|---|
| Input | \((B,T,D)\) |
| One input step \(x_t\) | \((B,D)\) |
| Hidden state \(h_t\) | \((B,H)\) |
| Input weights | \((H,D)\) |
| Recurrent weights | \((H,H)\) |
| Output sequence | \((B,T,H)\) |

The same matrices are reused at every time step. This is parameter sharing across time.

## Forward pass

1. Initialize \(h_0\), commonly to zeros.
2. Read \(x_t\) and combine its projection with the previous hidden-state projection.
3. Apply tanh to obtain \(h_t\).
4. Pass \(h_t\) to the next time step.
5. Use the final state for many-to-one tasks, or every state for sequence labeling.

The hidden state is not a literal buffer. It is repeatedly transformed, so information from far back must survive many nonlinear transitions.

## BPTT and gradient problem

The sequence is unrolled and gradients flow backward through recurrent transitions:
\[
\frac{\partial h_T}{\partial h_k}=
\prod_{t=k+1}^{T}\frac{\partial h_t}{\partial h_{t-1}}
\]
Repeated Jacobian products can shrink gradients (vanishing) or amplify them (exploding). Gradient clipping helps control exploding gradients but does not repair vanishing gradients.

## Comparison

| Property | Vanilla RNN | LSTM | GRU |
|---|---|---|---|
| State | Hidden only | Hidden + cell | Hidden only |
| Gates | None | Input, forget, output | Reset, update |
| Long memory | Difficult | Explicit cell path | Gated update |
| Parameters | Fewest | Often most | Often fewer than LSTM |
| Typical role | Baseline, short context | Complex/long dependencies | Compact gated baseline |

## Minimal PyTorch example

~~~python
import torch
from torch import nn

rnn = nn.RNN(input_size=12, hidden_size=32, batch_first=True)
x = torch.randn(8, 20, 12)
sequence_outputs, final_hidden = rnn(x)
print(sequence_outputs.shape)  # (8, 20, 32)
print(final_hidden.shape)      # (1, 8, 32)
~~~

## Strengths and limitations

- Strengths: simple, compact, useful baseline and teaching model.
- Limitations: weak long-range memory, vanishing/exploding gradients, sequential time dependency.
- Use it for short sequences and baseline experiments; compare LSTM/GRU for longer dependencies.

## Deep dives

- [Cell architecture](Architecture/README.md)
- [Mathematics and BPTT](Mathematical_Explanation/README.md)
- [PyTorch implementation](PyTorch_Implementation/README.md)
- [NumPy implementation](NumPy_Implementation/README.md)
- [Experiments](Experiments/README.md)

## References

- Elman (1990), Finding Structure in Time.
- Goodfellow, Bengio & Courville, Deep Learning, Chapter 10.
- [PyTorch RNN API](https://pytorch.org/docs/stable/generated/torch.nn.RNN.html)
