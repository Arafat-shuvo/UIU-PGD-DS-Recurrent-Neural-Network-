# Cell State and Hidden State

## Overview

LSTM adds a cell state and gates that regulate what information is forgotten, written, and exposed.

## What problem does it solve?

Often effective for longer dependencies and offers interpretable memory-control gates. The method is useful when the task requires processing ordered observations and learning patterns across time steps. Choose it based on sequence length, latency constraints, data volume, and the availability of future context.

## Architecture

```mermaid
flowchart LR
 X[Input x_t] --> G[Gates: f_t, i_t, o_t]
 H[Previous hidden h_t-1] --> G
 C[Previous cell c_t-1] --> F[Forget old memory]
 G --> F
 F --> U[Update cell state c_t]
 G --> U
 U --> O[Output gate]
 G --> O
 O --> Y[Hidden output h_t]
```

### Main components

- **Input:** a sequence of feature vectors, tokens, or observations.
- **Recurrent/state operation:** updates the representation as the sequence is processed.
- **State/output:** carries information forward or produces task-specific predictions.
- **Prediction head:** maps hidden representations to classes, values, or next-step tokens as required.

## Mathematical formulation

```text
f_t=σ(W_f[x_t,h_{t-1}]+b_f); i_t=σ(W_i[x_t,h_{t-1}]+b_i); c~_t=tanh(W_c[x_t,h_{t-1}]+b_c); c_t=f_t⊙c_{t-1}+i_t⊙c~_t; o_t=σ(W_o[x_t,h_{t-1}]+b_o); h_t=o_t⊙tanh(c_t)
```

Symbols such as x_t denote the current input, h_t a hidden representation, c_t an optional cell state, W learned weights, b biases, σ the sigmoid function, and ⊙ element-wise multiplication. Exact dimensions depend on input size, hidden size, and implementation conventions.

## How it works

Forget gate scales old cell memory; input gate controls candidate information written into memory; output gate controls which part of memory becomes the hidden state. The cell state provides a comparatively direct path for information and gradients across time.

1. Prepare the ordered input and define the sequence length and feature dimensions.
2. Initialize the hidden state (and cell state if the architecture uses one).
3. Process each time step using the architecture's state-transition rule.
4. Apply the output head at the final step or at every step, depending on the task.
5. Calculate the task loss and update shared parameters through backpropagation through time.

## Strengths

Often effective for longer dependencies and offers interpretable memory-control gates.

## Limitations

More parameters and computation than a basic RNN; sequential time steps limit parallelism.

## Difference from related models

Compared with GRU, standard LSTM has a separate cell state and three gate operations; GRU combines memory and hidden state and typically uses fewer parameters.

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
