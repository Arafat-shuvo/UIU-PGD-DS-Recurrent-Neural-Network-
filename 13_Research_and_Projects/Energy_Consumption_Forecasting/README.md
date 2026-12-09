# Energy Consumption Forecasting

## Overview

A recurrent forecaster maps a chronological window of observations to one or more future values.

## What problem does it solve?

Models temporal dependence and can accept variable-length sequences with suitable batching. The method is useful when the task requires processing ordered observations and learning patterns across time steps. Choose it based on sequence length, latency constraints, data volume, and the availability of future context.

## Architecture

```mermaid
flowchart LR
 D[Time-ordered observations] --> P[Preprocess and scale]
 P --> W[Create input windows]
 W --> R[Recurrent model]
 R --> F[Forecast horizon]
 F --> E[Evaluate MAE / RMSE]
```

### Main components

- **Input:** a sequence of feature vectors, tokens, or observations.
- **Recurrent/state operation:** updates the representation as the sequence is processed.
- **State/output:** carries information forward or produces task-specific predictions.
- **Prediction head:** maps hidden representations to classes, values, or next-step tokens as required.

## Mathematical formulation

```text
X_t=[x_{t-L+1},...,x_t]; h_k=f(x_k,h_{k-1}); ŷ_{t+1:t+H}=g(h_t)
```

Symbols such as x_t denote the current input, h_t a hidden representation, c_t an optional cell state, W learned weights, b biases, σ the sigmoid function, and ⊙ element-wise multiplication. Exact dimensions depend on input size, hidden size, and implementation conventions.

## How it works

Sort observations chronologically, split train/validation/test by time, fit preprocessing only on training data, construct sliding windows, train the recurrent model, then evaluate future horizons.

1. Prepare the ordered input and define the sequence length and feature dimensions.
2. Initialize the hidden state (and cell state if the architecture uses one).
3. Process each time step using the architecture's state-transition rule.
4. Apply the output head at the final step or at every step, depending on the task.
5. Calculate the task loss and update shared parameters through backpropagation through time.

## Strengths

Models temporal dependence and can accept variable-length sequences with suitable batching.

## Limitations

Can be sensitive to scaling, drift, leakage, window length, and autoregressive error accumulation.

## Difference from related models

Univariate models use one feature; multivariate models use several covariates. RNN, LSTM, and GRU differ in their recurrent cell, not the forecasting pipeline.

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
