# 09 Time Series Forecasting

Recurrent models for temporal forecasting.

## What this section covers

- **Univariate Forecasting:** focused concept, architecture or practical exercise.
- **Multivariate Forecasting:** focused concept, architecture or practical exercise.
- **Sliding Window:** focused concept, architecture or practical exercise.
- **RNN Forecasting:** focused concept, architecture or practical exercise.
- **LSTM Forecasting:** focused concept, architecture or practical exercise.
- **GRU Forecasting:** focused concept, architecture or practical exercise.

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
| [Univariate Forecasting](./Univariate_Forecasting/README.md) | A recurrent forecaster maps a chronological window of observations to one or more future values | Univariate models use one feature; multivariate models use several covariates. RNN, LSTM, and GRU differ in their recurrent cell, not the forecasting pipeline. | Temporal prediction |
| [Multivariate Forecasting](./Multivariate_Forecasting/README.md) | A recurrent forecaster maps a chronological window of observations to one or more future values | Univariate models use one feature; multivariate models use several covariates. RNN, LSTM, and GRU differ in their recurrent cell, not the forecasting pipeline. | Temporal prediction |
| [Sliding Window](./Sliding_Window/README.md) | A recurrent forecaster maps a chronological window of observations to one or more future values | Univariate models use one feature; multivariate models use several covariates. RNN, LSTM, and GRU differ in their recurrent cell, not the forecasting pipeline. | Sequence representation |
| [RNN Forecasting](./RNN_Forecasting/README.md) | A recurrent forecaster maps a chronological window of observations to one or more future values | Univariate models use one feature; multivariate models use several covariates. RNN, LSTM, and GRU differ in their recurrent cell, not the forecasting pipeline. | Temporal prediction |
| [LSTM Forecasting](./LSTM_Forecasting/README.md) | LSTM adds a cell state and gates that regulate what information is forgotten, written, and exposed | Compared with GRU, standard LSTM has a separate cell state and three gate operations; GRU combines memory and hidden state and typically uses fewer parameters. | Temporal prediction |
| [GRU Forecasting](./GRU_Forecasting/README.md) | GRU uses update and reset gates to control how much previous state is retained and how new candidate information is incorporated | Compared with LSTM, GRU generally has two gates and one state vector; compared with vanilla RNN, it adds learned gating. | Temporal prediction |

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
