# 11 Comparative Studies

Controlled architecture comparisons.

## What this section covers

- **RNN vs LSTM:** focused concept, architecture or practical exercise.
- **RNN vs GRU:** focused concept, architecture or practical exercise.
- **LSTM vs GRU:** focused concept, architecture or practical exercise.
- **Unidirectional vs Bidirectional:** focused concept, architecture or practical exercise.
- **Shallow vs Deep RNN:** focused concept, architecture or practical exercise.
- **Performance Comparison:** focused concept, architecture or practical exercise.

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
| [RNN vs LSTM](./RNN_vs_LSTM/README.md) | LSTM adds a cell state and gates that regulate what information is forgotten, written, and exposed | Compared with GRU, standard LSTM has a separate cell state and three gate operations; GRU combines memory and hidden state and typically uses fewer parameters. | Sequence representation |
| [RNN vs GRU](./RNN_vs_GRU/README.md) | GRU uses update and reset gates to control how much previous state is retained and how new candidate information is incorporated | Compared with LSTM, GRU generally has two gates and one state vector; compared with vanilla RNN, it adds learned gating. | Sequence representation |
| [LSTM vs GRU](./LSTM_vs_GRU/README.md) | LSTM adds a cell state and gates that regulate what information is forgotten, written, and exposed | Compared with GRU, standard LSTM has a separate cell state and three gate operations; GRU combines memory and hidden state and typically uses fewer parameters. | Sequence representation |
| [Unidirectional vs Bidirectional](./Unidirectional_vs_Bidirectional/README.md) | Two recurrent passes process a sequence in opposite directions; their hidden representations are combined at each position | Unlike a unidirectional model, it uses future context as well as past context; it increases compute and representation width. | Offline context-aware sequence tasks |
| [Shallow vs Deep RNN](./Shallow_vs_Deep_RNN/README.md) | Shallow vs Deep RNN is a focused study within 11 Comparative Studies | Compare this method against the closest alternatives using identical data splits, preprocessing, parameter budgets where possible, and task-appropriate metrics. | Sequence representation |
| [Performance Comparison](./Performance_Comparison/README.md) | Performance Comparison is a focused study within 11 Comparative Studies | Compare this method against the closest alternatives using identical data splits, preprocessing, parameter budgets where possible, and task-appropriate metrics. | Sequence representation |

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
