# Attention Based Seq2Seq

## Overview

An encoder maps a source sequence into a representation; a decoder generates a target sequence conditioned on that representation.

## What problem does it solve?

Handles input and output sequences with different lengths; useful for translation and sequence transformation. The method is useful when the task requires processing ordered observations and learning patterns across time steps. Choose it based on sequence length, latency constraints, data volume, and the availability of future context.

## Architecture

```mermaid
flowchart LR
 X[Source sequence] --> E[Recurrent encoder]
 E --> C[Context / encoded states]
 C --> D[Recurrent decoder]
 D --> Y[Target sequence]
```

### Main components

- **Input:** a sequence of feature vectors, tokens, or observations.
- **Recurrent/state operation:** updates the representation as the sequence is processed.
- **State/output:** carries information forward or produces task-specific predictions.
- **Prediction head:** maps hidden representations to classes, values, or next-step tokens as required.

## Mathematical formulation

```text
Encoder: h_t=f(x_t,h_{t-1}); Decoder: s_t=f(y_{t-1},s_{t-1},c); p(y_t)=softmax(Ws_t+b)
```

Symbols such as x_t denote the current input, h_t a hidden representation, c_t an optional cell state, W learned weights, b biases, σ the sigmoid function, and ⊙ element-wise multiplication. Exact dimensions depend on input size, hidden size, and implementation conventions.

## How it works

The encoder reads source tokens and produces a context representation or a sequence of states. The decoder predicts target tokens autoregressively, feeding previous target tokens or previous predictions back into itself.

1. Prepare the ordered input and define the sequence length and feature dimensions.
2. Initialize the hidden state (and cell state if the architecture uses one).
3. Process each time step using the architecture's state-transition rule.
4. Apply the output head at the final step or at every step, depending on the task.
5. Calculate the task loss and update shared parameters through backpropagation through time.

## Strengths

Handles input and output sequences with different lengths; useful for translation and sequence transformation.

## Limitations

A single fixed context vector can bottleneck long inputs; autoregressive inference is sequential.

## Difference from related models

Attention-based Seq2Seq lets the decoder access a weighted combination of encoder states rather than relying only on one fixed context vector.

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
