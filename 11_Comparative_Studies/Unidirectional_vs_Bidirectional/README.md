# Unidirectional vs Bidirectional

## Overview

Two recurrent passes process a sequence in opposite directions; their hidden representations are combined at each position.

## What problem does it solve?

Uses both left and right context for sequence labeling and offline classification. The method is useful when the task requires processing ordered observations and learning patterns across time steps. Choose it based on sequence length, latency constraints, data volume, and the availability of future context.

## Architecture

```mermaid
flowchart TB
 X[Input sequence x_1 ... x_T] --> F[Forward recurrent layer]
 X --> B[Backward recurrent layer]
 F --> C[Concatenate states]
 B --> C
 C --> Y[Output / prediction]
```

### Main components

- **Input:** a sequence of feature vectors, tokens, or observations.
- **Recurrent/state operation:** updates the representation as the sequence is processed.
- **State/output:** carries information forward or produces task-specific predictions.
- **Prediction head:** maps hidden representations to classes, values, or next-step tokens as required.

## Mathematical formulation

```text
h_t = [→h_t ; ←h_t] (concatenation is common; sum is another option)
```

Symbols such as x_t denote the current input, h_t a hidden representation, c_t an optional cell state, W learned weights, b biases, σ the sigmoid function, and ⊙ element-wise multiplication. Exact dimensions depend on input size, hidden size, and implementation conventions.

## How it works

The forward layer reads from first to last time step. The backward layer reads from last to first. Their states are concatenated or otherwise merged before prediction.

1. Prepare the ordered input and define the sequence length and feature dimensions.
2. Initialize the hidden state (and cell state if the architecture uses one).
3. Process each time step using the architecture's state-transition rule.
4. Apply the output head at the final step or at every step, depending on the task.
5. Calculate the task loss and update shared parameters through backpropagation through time.

## Strengths

Uses both left and right context for sequence labeling and offline classification.

## Limitations

Requires access to the full sequence, so it is unsuitable for strictly causal streaming prediction without modification.

## Difference from related models

Unlike a unidirectional model, it uses future context as well as past context; it increases compute and representation width.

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
