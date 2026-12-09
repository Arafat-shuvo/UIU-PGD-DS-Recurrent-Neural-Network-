# LSTM Cell: Detailed Architecture

~~~mermaid
flowchart LR
 Z["zₜ = [xₜ, hₜ₋₁]"] --> AFF["Affine transform to 4H"]
 AFF --> SPLIT["Split into i, f, g, o"]
 SPLIT --> I["i = sigmoid"]
 SPLIT --> F["f = sigmoid"]
 SPLIT --> G["g = tanh"]
 SPLIT --> O["o = sigmoid"]
 CP["cₜ₋₁"] --> KEEP["f ⊙ cₜ₋₁"]
 F --> KEEP
 I --> WRITE["i ⊙ g"]
 G --> WRITE
 KEEP --> SUM((+))
 WRITE --> SUM
 SUM --> CT["cₜ"]
 CT --> TAN["tanh"]
 TAN --> MUL["o ⊙ tanh(cₜ)"]
 O --> MUL
 MUL --> HT["hₜ"]
~~~

## Fused equations

Let \(z_t=[x_t,h_{t-1}]\). A fused layer calculates:
\[
[i_t^{pre},f_t^{pre},g_t^{pre},o_t^{pre}]=z_tW+b
\]
where \(W\) maps \(D+H\) to \(4H\). Apply sigmoid to \(i,f,o\), tanh to \(g\). Gate ordering is framework-specific; inspect source/checkpoints before assuming an order.

## Cell-state highway

\[
c_t=f_t\odot c_{t-1}+i_t\odot g_t
\]
When forget values remain near one, information and gradients can flow through the additive cell path with less attenuation. Other paths still influence total gradient behavior.

## Parameter count

For one direction and one layer, common PyTorch-style two-bias parameterization:
\[
N=4H(D+H)+8H
\]
A single-bias implementation has \(4H(D+H)+4H\). Bidirectionality approximately doubles a layer's recurrent parameters.

## Common mistakes

- Treating cell state \(c_t\) and hidden state \(h_t\) as interchangeable.
- Using the wrong activation for the candidate.
- Forgetting PyTorch returns output plus the pair \((h_n,c_n)\).
- Assuming batch_first changes hidden-state tensor layout.
