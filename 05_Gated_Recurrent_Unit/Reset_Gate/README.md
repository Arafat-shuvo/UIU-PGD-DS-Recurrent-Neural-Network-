# GRU Reset Gate

The reset gate controls how strongly previous hidden information contributes to candidate generation.

\[
r_t=\sigma(W_rx_t+U_rh_{t-1}+b_r)
\]
\[
h_{t-1}^{reset}=r_t\odot h_{t-1}
\]

~~~mermaid
flowchart LR
 X["xₜ"] --> A["Affine projection"]
 H["hₜ₋₁"] --> A
 A --> S["Sigmoid"]
 S --> R["Reset vector rₜ"]
 H --> M["rₜ ⊙ hₜ₋₁"]
 R --> M
 M --> C["Candidate computation"]
~~~

- \(r_t\approx0\): suppress old-state contribution for that coordinate in the candidate.
- \(r_t\approx1\): allow more old-state information into the candidate.
- It does not directly erase the current hidden state; the update gate controls the final state blend.

The gate is coordinate-wise and depends on the current input and previous state.
