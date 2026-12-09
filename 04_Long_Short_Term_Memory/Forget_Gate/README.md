# LSTM Forget Gate

The forget gate decides how much of each previous cell-state coordinate should remain.

\[
f_t=\sigma(W_f[x_t,h_{t-1}]+b_f),\qquad
c_t^{retained}=f_t\odot c_{t-1}
\]

~~~mermaid
flowchart LR
 X["xₜ"] --> A["Affine projection"]
 H["hₜ₋₁"] --> A
 A --> S["Sigmoid"]
 S --> F["Forget vector fₜ"]
 C["Old cell cₜ₋₁"] --> M["Element-wise product"]
 F --> M
 M --> R["Retained memory"]
~~~

- \(f_t\approx1\): retain that coordinate.
- \(f_t\approx0\): discard most of that coordinate.
- Intermediate values: partial retention.

It is coordinate-wise and input-dependent, not one scalar switch for the entire memory. The retained contribution is later added to the input-gated candidate.
