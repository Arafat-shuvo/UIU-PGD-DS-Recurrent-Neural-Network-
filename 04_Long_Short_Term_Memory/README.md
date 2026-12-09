# 04 Long Short Term Memory

Long Short-Term Memory networks.

## What this section covers

- **LSTM Architecture:** focused concept, architecture or practical exercise.
- **Forget Gate:** focused concept, architecture or practical exercise.
- **Input Gate:** focused concept, architecture or practical exercise.
- **Candidate Cell State:** focused concept, architecture or practical exercise.
- **Output Gate:** focused concept, architecture or practical exercise.
- **Cell State and Hidden State:** focused concept, architecture or practical exercise.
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
| [LSTM Architecture](./LSTM_Architecture/README.md) | LSTM adds a cell state and gates that regulate what information is forgotten, written, and exposed | Compared with GRU, standard LSTM has a separate cell state and three gate operations; GRU combines memory and hidden state and typically uses fewer parameters. | Sequence representation |
| [Forget Gate](./Forget_Gate/README.md) | LSTM adds a cell state and gates that regulate what information is forgotten, written, and exposed | Compared with GRU, standard LSTM has a separate cell state and three gate operations; GRU combines memory and hidden state and typically uses fewer parameters. | Memory control |
| [Input Gate](./Input_Gate/README.md) | LSTM adds a cell state and gates that regulate what information is forgotten, written, and exposed | Compared with GRU, standard LSTM has a separate cell state and three gate operations; GRU combines memory and hidden state and typically uses fewer parameters. | Memory control |
| [Candidate Cell State](./Candidate_Cell_State/README.md) | LSTM adds a cell state and gates that regulate what information is forgotten, written, and exposed | Compared with GRU, standard LSTM has a separate cell state and three gate operations; GRU combines memory and hidden state and typically uses fewer parameters. | Memory control |
| [Output Gate](./Output_Gate/README.md) | LSTM adds a cell state and gates that regulate what information is forgotten, written, and exposed | Compared with GRU, standard LSTM has a separate cell state and three gate operations; GRU combines memory and hidden state and typically uses fewer parameters. | Memory control |
| [Cell State and Hidden State](./Cell_State_and_Hidden_State/README.md) | LSTM adds a cell state and gates that regulate what information is forgotten, written, and exposed | Compared with GRU, standard LSTM has a separate cell state and three gate operations; GRU combines memory and hidden state and typically uses fewer parameters. | Memory control |
| [NumPy Implementation](./NumPy_Implementation/README.md) | LSTM adds a cell state and gates that regulate what information is forgotten, written, and exposed | Compared with GRU, standard LSTM has a separate cell state and three gate operations; GRU combines memory and hidden state and typically uses fewer parameters. | Implementation and validation |
| [PyTorch Implementation](./PyTorch_Implementation/README.md) | LSTM adds a cell state and gates that regulate what information is forgotten, written, and exposed | Compared with GRU, standard LSTM has a separate cell state and three gate operations; GRU combines memory and hidden state and typically uses fewer parameters. | Implementation and validation |
| [Experiments](./Experiments/README.md) | LSTM adds a cell state and gates that regulate what information is forgotten, written, and exposed | Compared with GRU, standard LSTM has a separate cell state and three gate operations; GRU combines memory and hidden state and typically uses fewer parameters. | Implementation and validation |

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
