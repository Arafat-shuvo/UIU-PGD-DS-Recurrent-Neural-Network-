# 08 Attention Mechanisms

Attention mechanisms for recurrent sequence models.

## What this section covers

- **Attention Concept:** focused concept, architecture or practical exercise.
- **Bahdanau Attention:** focused concept, architecture or practical exercise.
- **Luong Attention:** focused concept, architecture or practical exercise.
- **Attention Based Seq2Seq:** focused concept, architecture or practical exercise.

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
| [Attention Concept](./Attention_Concept/README.md) | Attention computes relevance weights over encoder states so each decoder step can focus on the most useful input positions | Bahdanau additive attention uses a learned feed-forward scoring function; Luong attention uses multiplicative/dot-style scoring variants. | Input alignment |
| [Bahdanau Attention](./Bahdanau_Attention/README.md) | Attention computes relevance weights over encoder states so each decoder step can focus on the most useful input positions | Bahdanau additive attention uses a learned feed-forward scoring function; Luong attention uses multiplicative/dot-style scoring variants. | Input alignment |
| [Luong Attention](./Luong_Attention/README.md) | Attention computes relevance weights over encoder states so each decoder step can focus on the most useful input positions | Bahdanau additive attention uses a learned feed-forward scoring function; Luong attention uses multiplicative/dot-style scoring variants. | Input alignment |
| [Attention Based Seq2Seq](./Attention_Based_Seq2Seq/README.md) | An encoder maps a source sequence into a representation; a decoder generates a target sequence conditioned on that representation | Attention-based Seq2Seq lets the decoder access a weighted combination of encoder states rather than relying only on one fixed context vector. | Input alignment |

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
