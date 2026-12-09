# GRU Cell: Detailed Architecture

~~~mermaid
flowchart TB
 X["xₜ"] --> RX["Input projections"]
 HP["hₜ₋₁"] --> RH["Recurrent projections"]
 RX --> R["rₜ = sigmoid"]
 RH --> R
 RX --> Z["zₜ = sigmoid"]
 RH --> Z
 HP --> RM["rₜ ⊙ hₜ₋₁"]
 R --> RM
 RM --> CAND["Candidate tanh"]
 RX --> CAND
 CAND --> BLEND["(1-zₜ)hₜ₋₁ + zₜh~ₜ"]
 HP --> BLEND
 Z --> BLEND
 BLEND --> H["hₜ"]
~~~

## Equations and convention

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

Reset modulates the previous state used for candidate generation. Update interpolates previous state and candidate. Other conventions reverse the update-gate interpretation.

## Tensor dimensions

For batch \(B\), input \(D\), hidden \(H\): input \((B,D)\); hidden, gates and candidate \((B,H)\). Input matrices map \(D\to H\), recurrent matrices map \(H\to H\).

## Difference from LSTM

GRU interpolates a single hidden state. LSTM updates a separate cell state additively and exposes it through an output gate. These are different information pathways, not a guarantee of a particular accuracy ranking.
