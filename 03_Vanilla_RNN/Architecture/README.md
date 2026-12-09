# Vanilla RNN Cell Architecture

~~~mermaid
flowchart TB
 X["Input xₜ: B × D"] --> IX["Input projection"]
 HP["Previous hₜ₋₁: B × H"] --> HH["Recurrent projection"]
 IX --> SUM((+))
 HH --> SUM
 SUM --> ACT["tanh"]
 ACT --> H["New hₜ: B × H"]
 H --> NEXT["Next time step"]
~~~

## Exact computation

\[
h_t=\tanh(x_tW_{ih}^{T}+b_{ih}+h_{t-1}W_{hh}^{T}+b_{hh})
\]

- Input \(x_t\): \((B,D)\); previous/new state: \((B,H)\).
- Input matrix \(W_{ih}\): \((H,D)\); recurrent matrix \(W_{hh}\): \((H,H)\).
- Both biases have shape \((H)\) in the common PyTorch parameterization.
- tanh bounds each hidden coordinate to (-1, 1), but saturated activations have small derivatives.

## Unrolling

A sequence of length \(T\) is the same cell repeated \(T\) times. It is not a collection of \(T\) independent networks. The hidden state connects adjacent copies and all copies share weights.

## Output patterns

- Many-to-one: classify a full sequence using \(h_T\).
- Many-to-many: predict from each \(h_t\).
- One-to-many: generate a sequence recurrently from a start input.

A linear head maps hidden width \(H\) to classes/features \(C\): \(y_t=W_oh_t+b_o\).

## Compute

Dense work per step is approximately \(O(B(DH+H^2))\); multiply by \(T\) for the full sequence. The recurrent dependency limits parallel computation across time.
