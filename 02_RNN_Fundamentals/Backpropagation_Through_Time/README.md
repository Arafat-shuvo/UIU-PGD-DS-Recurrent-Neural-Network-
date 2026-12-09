# Backpropagation Through Time

## Overview

Backpropagation Through Time is a focused study within 02 RNN Fundamentals. It explains the concept, data flow, mathematical operation, implementation choices, and practical use cases.

## What problem does it solve?

Shares parameters across time and models ordered dependencies. The method is useful when the task requires processing ordered observations and learning patterns across time steps. Choose it based on sequence length, latency constraints, data volume, and the availability of future context.

## Architecture

```mermaid
flowchart LR
 X[Input sequence] --> F[Forward unroll over time]
 F --> L[Sequence loss]
 L --> B[Backpropagate through time]
 B --> G[Accumulate parameter gradients]
 G --> U[Optimizer update]
```

### Main components

- **Input:** a sequence of feature vectors, tokens, or observations.
- **Recurrent/state operation:** updates the representation as the sequence is processed.
- **State/output:** carries information forward or produces task-specific predictions.
- **Prediction head:** maps hidden representations to classes, values, or next-step tokens as required.

## Mathematical formulation

```text
h_t = f_θ(x_t, h_{t-1});  ŷ = g_φ(h_1, ..., h_T)
```

Symbols such as x_t denote the current input, h_t a hidden representation, c_t an optional cell state, W learned weights, b biases, σ the sigmoid function, and ⊙ element-wise multiplication. Exact dimensions depend on input size, hidden size, and implementation conventions.

## How it works

Start with a sequence of feature vectors. At each time step, update the recurrent representation using the current input and prior state. A task-specific head converts the resulting state or state sequence into predictions. Train with an appropriate loss and backpropagation through time.

1. Prepare the ordered input and define the sequence length and feature dimensions.
2. Initialize the hidden state (and cell state if the architecture uses one).
3. Process each time step using the architecture's state-transition rule.
4. Apply the output head at the final step or at every step, depending on the task.
5. Calculate the task loss and update shared parameters through backpropagation through time.

## Strengths

Shares parameters across time and models ordered dependencies.

## Limitations

Sequential dependency can limit parallel execution; performance depends on sequence length, data quality, and optimization.

## Difference from related models

Compare this method against the closest alternatives using identical data splits, preprocessing, parameter budgets where possible, and task-appropriate metrics.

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
