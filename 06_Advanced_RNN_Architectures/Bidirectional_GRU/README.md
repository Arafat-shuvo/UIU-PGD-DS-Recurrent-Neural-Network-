# Bidirectional GRU

## Overview

GRU uses update and reset gates to control how much previous state is retained and how new candidate information is incorporated.

## What problem does it solve?

Usually simpler and lighter than standard LSTM while still addressing basic RNN gradient limitations. The method is useful when the task requires processing ordered observations and learning patterns across time steps. Choose it based on sequence length, latency constraints, data volume, and the availability of future context.

## Architecture

```mermaid
flowchart LR
 X[Input x_t] --> Z[Update gate z_t]
 H[Previous hidden h_t-1] --> Z
 X --> R[Reset gate r_t]
 H --> R
 R --> C[Candidate hidden state]
 X --> C
 Z --> M[Blend old and candidate state]
 H --> M
 C --> M
 M --> Y[Hidden output h_t]
```

### Main components

- **Input:** a sequence of feature vectors, tokens, or observations.
- **Recurrent/state operation:** updates the representation as the sequence is processed.
- **State/output:** carries information forward or produces task-specific predictions.
- **Prediction head:** maps hidden representations to classes, values, or next-step tokens as required.

## Mathematical formulation

```text
z_t=σ(W_z[x_t,h_{t-1}]); r_t=σ(W_r[x_t,h_{t-1}]); h~_t=tanh(W_h[x_t,r_t⊙h_{t-1}]); h_t=(1-z_t)⊙h_{t-1}+z_t⊙h~_t (gate convention may be reversed by implementation)
```

Symbols such as x_t denote the current input, h_t a hidden representation, c_t an optional cell state, W learned weights, b biases, σ the sigmoid function, and ⊙ element-wise multiplication. Exact dimensions depend on input size, hidden size, and implementation conventions.

## How it works

The reset gate controls how much past state contributes to the candidate. The update gate blends the previous hidden state with the candidate. There is no separate cell state in the standard GRU.

1. Prepare the ordered input and define the sequence length and feature dimensions.
2. Initialize the hidden state (and cell state if the architecture uses one).
3. Process each time step using the architecture's state-transition rule.
4. Apply the output head at the final step or at every step, depending on the task.
5. Calculate the task loss and update shared parameters through backpropagation through time.

## Strengths

Usually simpler and lighter than standard LSTM while still addressing basic RNN gradient limitations.

## Limitations

Less explicit separation of memory and output; the best choice depends on dataset and compute budget.

## Difference from related models

Compared with LSTM, GRU generally has two gates and one state vector; compared with vanilla RNN, it adds learned gating.

For a fair experiment, compare against relevant alternatives with identical data splits, preprocessing, evaluation metrics, and clearly documented parameter settings.

## Implementation plan

- [ ] Build a small synthetic example and verify tensor shapes.
- [ ] Implement the core operation in NumPy where educationally useful.
- [ ] Implement training and inference with PyTorch.
- [ ] Add unit tests for output shapes, gradients, and edge cases.
- [ ] Record seed, optimizer, learning rate, batch size, sequence length, and hidden size.
- [ ] Report validation/test metrics and limitations only after running the experiment.

## Suggested experiment

Use a small sequence classification or forecasting dataset. Establish a simple baseline, train this model, vary one hyperparameter at a time, and plot training/validation loss. Keep test data untouched until model selection is complete.

## References

Add the original publication for this architecture and the relevant PyTorch documentation here. Clearly label any reproduced or adapted code and cite its source.
