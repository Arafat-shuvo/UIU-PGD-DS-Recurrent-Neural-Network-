# LSTM Input Gate

The input gate controls how much candidate information is written into cell memory.

\[
i_t=\sigma(W_i[x_t,h_{t-1}]+b_i)
\]
\[
\tilde c_t=\tanh(W_c[x_t,h_{t-1}]+b_c),\quad
c_t^{write}=i_t\odot\tilde c_t
\]

~~~mermaid
flowchart TB
 IN["xₜ and hₜ₋₁"] --> A["Learned projections"]
 A --> I["Input gate: sigmoid"]
 A --> G["Candidate: tanh"]
 I --> M["Element-wise multiply"]
 G --> M
 M --> W["Controlled write vector"]
~~~

The gate is a mask in \((0,1)\); the candidate is signed content in \((-1,1)\). The product controls the new information contribution. It is added to retained memory rather than replacing the cell state.
