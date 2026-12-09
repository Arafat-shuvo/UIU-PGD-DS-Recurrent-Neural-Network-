# 10 NLP Applications

Natural language processing with recurrent models.

## What this section covers

- **Text Classification:** focused concept, architecture or practical exercise.
- **Sentiment Analysis:** focused concept, architecture or practical exercise.
- **Next Word Prediction:** focused concept, architecture or practical exercise.
- **Language Modeling:** focused concept, architecture or practical exercise.
- **Text Generation:** focused concept, architecture or practical exercise.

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
| [Text Classification](./Text_Classification/README.md) | A recurrent NLP pipeline converts tokens or acoustic frames into sequential feature vectors and learns contextual representations | Text classification usually predicts one label per sequence; language modeling predicts a next-token distribution at every position; sequence labeling predicts per-token labels. | Sequence/NLP task |
| [Sentiment Analysis](./Sentiment_Analysis/README.md) | A recurrent NLP pipeline converts tokens or acoustic frames into sequential feature vectors and learns contextual representations | Text classification usually predicts one label per sequence; language modeling predicts a next-token distribution at every position; sequence labeling predicts per-token labels. | Sequence/NLP task |
| [Next Word Prediction](./Next_Word_Prediction/README.md) | A recurrent NLP pipeline converts tokens or acoustic frames into sequential feature vectors and learns contextual representations | Text classification usually predicts one label per sequence; language modeling predicts a next-token distribution at every position; sequence labeling predicts per-token labels. | Sequence/NLP task |
| [Language Modeling](./Language_Modeling/README.md) | A recurrent NLP pipeline converts tokens or acoustic frames into sequential feature vectors and learns contextual representations | Text classification usually predicts one label per sequence; language modeling predicts a next-token distribution at every position; sequence labeling predicts per-token labels. | Sequence/NLP task |
| [Text Generation](./Text_Generation/README.md) | A recurrent NLP pipeline converts tokens or acoustic frames into sequential feature vectors and learns contextual representations | Text classification usually predicts one label per sequence; language modeling predicts a next-token distribution at every position; sequence labeling predicts per-token labels. | Sequence/NLP task |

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
