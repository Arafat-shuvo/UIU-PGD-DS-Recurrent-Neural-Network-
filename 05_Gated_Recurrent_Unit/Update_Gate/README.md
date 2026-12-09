# GRU Update Gate

The update gate controls interpolation between previous hidden state and candidate.

Using this repository's convention:
\[
z_t=\sigma(W_zx_t+U_zh_{t-1}+b_z)
\]
\[
h_t=(1-z_t)\odot h_{t-1}+z_t\odot\tilde h_t
\]

- \(z_t\approx0\): preserve mostly the previous state.
- \(z_t\approx1\): use mostly the candidate.
- Intermediate values: blend the two.

Some references reverse this convention. Inspect the exact equation used by a paper or framework before assigning semantic meaning to a gate value.

~~~mermaid
flowchart TB
 OLD["Previous hₜ₋₁"] --> KEEP["(1-zₜ) ⊙ hₜ₋₁"]
 Z["Update zₜ"] --> KEEP
 Z --> NEW["zₜ ⊙ candidate"]
 C["Candidate h~ₜ"] --> NEW
 KEEP --> SUM((+))
 NEW --> SUM
 SUM --> NEXT["New hₜ"]
~~~
