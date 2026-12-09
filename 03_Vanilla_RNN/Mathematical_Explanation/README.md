# Vanilla RNN Mathematics and BPTT

## State transition

\[
a_t=W_{ih}x_t+W_{hh}h_{t-1}+b,\quad h_t=\phi(a_t)
\]
The transition is a nonlinear discrete-time dynamical system with shared parameters.

## Vanishing and exploding gradients

\[
\frac{\partial h_T}{\partial h_k}=
\prod_{t=k+1}^{T}\frac{\partial h_t}{\partial h_{t-1}}
\]
If transition Jacobians repeatedly contract, gradients decay; if they expand, gradients can explode. For tanh:
\[
\frac{d}{da}\tanh(a)=1-\tanh^2(a)
\]
Large-magnitude activations saturate and produce small derivatives.

## Shape example

For \(B=2,D=3,H=4,T=5\): each input step is \(2\times3\), each hidden state is \(2\times4\), and the complete hidden sequence is \(2\times5\times4\). The recurrent matrix is \(4\times4\) and is reused five times.

## Parameter count

With separate input and recurrent biases:
\[
N=HD+H^2+2H
\]
A linear output head to \(C\) classes adds \(CH+C\).

## Remedies and caveats

Gradient clipping controls large gradients; normalization and initialization improve optimization; truncated BPTT limits memory/compute but approximates full gradients. Gated cells provide alternative information paths but must still be evaluated empirically.
