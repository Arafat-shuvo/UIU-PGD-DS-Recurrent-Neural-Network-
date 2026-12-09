# Mathematical Explanation

## Overview

A basic recurrent cell reuses the same input-to-hidden and hidden-to-hidden weights at every time step.

## What problem does it solve?

Simple, parameter-efficient, and useful as a baseline for sequence tasks. The method is useful when the task requires processing ordered observations and learning patterns across time steps. Choose it based on sequence length, latency constraints, data volume, and the availability of future context.

## Architecture

```mermaid
flowchart LR
 X[Input sequence x_1 ... x_T] --> R[Recurrent cell]
 H[Previous hidden state h_t-1] --> R
 R --> H2[Updated hidden state h_t]
 H2 --> N[Next time step]
 H2 --> Y[Task output]
```

### Main components

- **Input:** a sequence of feature vectors, tokens, or observations.
- **Recurrent/state operation:** updates the representation as the sequence is processed.
- **State/output:** carries information forward or produces task-specific predictions.
- **Prediction head:** maps hidden representations to classes, values, or next-step tokens as required.

## Mathematical formulation

```text
h_t = tanh(W_xh x_t + W_hh h_{t-1} + b_h);  y_t = g(W_hy h_t + b_y)
```

Symbols such as x_t denote the current input, h_t a hidden representation, c_t an optional cell state, W learned weights, b biases, σ the sigmoid function, and ⊙ element-wise multiplication. Exact dimensions depend on input size, hidden size, and implementation conventions.

## How it works

At each time step, the cell combines the current input with the previous hidden state. The resulting state is passed to the next time step and optionally to an output head. Training differentiates through the unrolled sequence using BPTT.

1. Prepare the ordered input and define the sequence length and feature dimensions.
2. Initialize the hidden state (and cell state if the architecture uses one).
3. Process each time step using the architecture's state-transition rule.
4. Apply the output head at the final step or at every step, depending on the task.
5. Calculate the task loss and update shared parameters through backpropagation through time.

## Strengths

Simple, parameter-efficient, and useful as a baseline for sequence tasks.

## Limitations

Long-range dependencies are difficult because repeated Jacobian products can cause vanishing or exploding gradients.

## Difference from related models

Unlike LSTM and GRU, vanilla RNN has no explicit gates or separate cell-memory state.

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
