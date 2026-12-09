# 15 Research Notes

Research literature and notes.

## What this section covers

- **Important Papers:** focused concept, architecture or practical exercise.
- **Research Papers Summary:** focused concept, architecture or practical exercise.
- **Further Readings:** focused concept, architecture or practical exercise.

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
| [Important Papers](./Important_Papers/README.md) | Important Papers is a focused study within 15 Research Notes | Compare this method against the closest alternatives using identical data splits, preprocessing, parameter budgets where possible, and task-appropriate metrics. | Sequence representation |
| [Research Papers Summary](./Research_Papers_Summary/README.md) | Research Papers Summary is a focused study within 15 Research Notes | Compare this method against the closest alternatives using identical data splits, preprocessing, parameter budgets where possible, and task-appropriate metrics. | Sequence representation |
| [Further Readings](./Further_Readings/README.md) | Further Readings is a focused study within 15 Research Notes | Compare this method against the closest alternatives using identical data splits, preprocessing, parameter budgets where possible, and task-appropriate metrics. | Sequence representation |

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
