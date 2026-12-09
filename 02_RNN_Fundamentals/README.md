# 02 RNN Fundamentals

Mathematical foundations and gradient behaviour.

## What this section covers

- **Neuron and Hidden State:** focused concept, architecture or practical exercise.
- **Forward Propagation:** focused concept, architecture or practical exercise.
- **Backpropagation:** focused concept, architecture or practical exercise.
- **Backpropagation Through Time:** focused concept, architecture or practical exercise.
- **Vanishing Gradient:** focused concept, architecture or practical exercise.
- **Exploding Gradient:** focused concept, architecture or practical exercise.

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
| [Neuron and Hidden State](./Neuron_and_Hidden_State/README.md) | Neuron and Hidden State is a focused study within 02 RNN Fundamentals | Compare this method against the closest alternatives using identical data splits, preprocessing, parameter budgets where possible, and task-appropriate metrics. | Sequence representation |
| [Forward Propagation](./Forward_Propagation/README.md) | Forward Propagation is a focused study within 02 RNN Fundamentals | Compare this method against the closest alternatives using identical data splits, preprocessing, parameter budgets where possible, and task-appropriate metrics. | Sequence representation |
| [Backpropagation](./Backpropagation/README.md) | Backpropagation is a focused study within 02 RNN Fundamentals | Compare this method against the closest alternatives using identical data splits, preprocessing, parameter budgets where possible, and task-appropriate metrics. | Training dynamics |
| [Backpropagation Through Time](./Backpropagation_Through_Time/README.md) | Backpropagation Through Time is a focused study within 02 RNN Fundamentals | Compare this method against the closest alternatives using identical data splits, preprocessing, parameter budgets where possible, and task-appropriate metrics. | Training dynamics |
| [Vanishing Gradient](./Vanishing_Gradient/README.md) | Vanishing Gradient is a focused study within 02 RNN Fundamentals | Compare this method against the closest alternatives using identical data splits, preprocessing, parameter budgets where possible, and task-appropriate metrics. | Training dynamics |
| [Exploding Gradient](./Exploding_Gradient/README.md) | Exploding Gradient is a focused study within 02 RNN Fundamentals | Compare this method against the closest alternatives using identical data splits, preprocessing, parameter budgets where possible, and task-appropriate metrics. | Training dynamics |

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
