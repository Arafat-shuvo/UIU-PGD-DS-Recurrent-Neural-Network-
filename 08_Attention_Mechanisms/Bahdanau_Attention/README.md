# Bahdanau Attention

## Overview

Attention computes relevance weights over encoder states so each decoder step can focus on the most useful input positions.

## What problem does it solve?

Improves access to long input sequences and makes alignment patterns inspectable. The method is useful when the task requires processing ordered observations and learning patterns across time steps. Choose it based on sequence length, latency constraints, data volume, and the availability of future context.

## Architecture

```mermaid
flowchart LR
 E[Encoder hidden states] --> A[Attention score]
 H[Decoder previous state] --> A
 A --> W[Softmax alignment weights]
 W --> C[Weighted context vector]
 E --> C
 C --> D[Decoder]
 D --> Y[Output]
```

### Main components

- **Input:** a sequence of feature vectors, tokens, or observations.
- **Recurrent/state operation:** updates the representation as the sequence is processed.
- **State/output:** carries information forward or produces task-specific predictions.
- **Prediction head:** maps hidden representations to classes, values, or next-step tokens as required.

## Mathematical formulation

```text
e_{t,i}=score(s_{t-1},h_i); α_{t,i}=softmax_i(e_{t,i}); c_t=Σ_i α_{t,i}h_i
```

Symbols such as x_t denote the current input, h_t a hidden representation, c_t an optional cell state, W learned weights, b biases, σ the sigmoid function, and ⊙ element-wise multiplication. Exact dimensions depend on input size, hidden size, and implementation conventions.

## How it works

A scoring function compares the decoder state with each encoder state. Softmax converts scores to alignment weights. Their weighted sum forms a context vector supplied to the decoder.

1. Prepare the ordered input and define the sequence length and feature dimensions.
2. Initialize the hidden state (and cell state if the architecture uses one).
3. Process each time step using the architecture's state-transition rule.
4. Apply the output head at the final step or at every step, depending on the task.
5. Calculate the task loss and update shared parameters through backpropagation through time.

## Strengths

Improves access to long input sequences and makes alignment patterns inspectable.

## Limitations

Adds computation proportional to source length per decoder step; attention weights are not automatically causal explanations.

## Difference from related models

Bahdanau additive attention uses a learned feed-forward scoring function; Luong attention uses multiplicative/dot-style scoring variants.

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
