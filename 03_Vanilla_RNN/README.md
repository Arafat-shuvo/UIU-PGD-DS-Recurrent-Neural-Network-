# 03 Vanilla RNN

Vanilla recurrent neural networks.

## What this section covers

- **Architecture:** focused concept, architecture or practical exercise.
- **Mathematical Explanation:** focused concept, architecture or practical exercise.
- **NumPy Implementation:** focused concept, architecture or practical exercise.
- **PyTorch Implementation:** focused concept, architecture or practical exercise.
- **Experiments:** focused concept, architecture or practical exercise.

## How the family works

Most recurrent systems maintain a state that is updated as each time step arrives. The exact state transition, gating mechanism, directionality, and output head distinguish the variants in this section.

```mermaid
flowchart LR
 X[Ordered input sequence] --> P[Feature representation]
 P --> R[Recurrent computation]
 R --> S[Hidden state sequence]
 S --> H[Task-specific head]
 H --> Y[Prediction]
```

## Topic comparison

| Topic | Main idea | What makes it different | Typical use |
|---|---|---|---|
| [Architecture](./Architecture/README.md) | A basic recurrent cell reuses the same input-to-hidden and hidden-to-hidden weights at every time step | Unlike LSTM and GRU, vanilla RNN has no explicit gates or separate cell-memory state. | Sequence representation |
| [Mathematical Explanation](./Mathematical_Explanation/README.md) | A basic recurrent cell reuses the same input-to-hidden and hidden-to-hidden weights at every time step | Unlike LSTM and GRU, vanilla RNN has no explicit gates or separate cell-memory state. | Sequence representation |
| [NumPy Implementation](./NumPy_Implementation/README.md) | A basic recurrent cell reuses the same input-to-hidden and hidden-to-hidden weights at every time step | Unlike LSTM and GRU, vanilla RNN has no explicit gates or separate cell-memory state. | Implementation and validation |
| [PyTorch Implementation](./PyTorch_Implementation/README.md) | A basic recurrent cell reuses the same input-to-hidden and hidden-to-hidden weights at every time step | Unlike LSTM and GRU, vanilla RNN has no explicit gates or separate cell-memory state. | Implementation and validation |
| [Experiments](./Experiments/README.md) | A basic recurrent cell reuses the same input-to-hidden and hidden-to-hidden weights at every time step | Unlike LSTM and GRU, vanilla RNN has no explicit gates or separate cell-memory state. | Implementation and validation |

## How to study this section

1. Begin with the conceptual overview and diagram.
2. Trace the data flow and define every tensor shape.
3. Derive or verify the mathematical equations.
4. Implement a minimal example before training on a real dataset.
5. Compare variants with the same data split and evaluation protocol.

## Evaluation and reporting

Report task-appropriate metrics (for classification: macro-F1, precision, recall, and confusion matrix; for regression/forecasting: MAE, RMSE, and horizon-wise error). Include training time, parameter count, and limitations where relevant. Never compare scores obtained from different splits as if they were directly comparable.

## References

Add the original paper and reliable documentation for each architecture before claiming a reproduction. Distinguish textbook descriptions, third-party implementations, and independently measured results.
