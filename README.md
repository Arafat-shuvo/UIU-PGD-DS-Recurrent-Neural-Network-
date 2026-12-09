# UIU PGD in Data Science — Recurrent Neural Networks

A detailed learning and implementation reference for recurrent neural networks, prepared alongside the PGD in Data Science programme at United International University (UIU).

## Contents and architecture families

- [01 Introduction to RNN](./01_Introduction_to_RNN/README.md) — RNN foundations and sequential learning
- [02 RNN Fundamentals](./02_RNN_Fundamentals/README.md) — Mathematical foundations and gradient behaviour
- [03 Vanilla RNN](./03_Vanilla_RNN/README.md) — Vanilla recurrent neural networks
- [04 Long Short Term Memory](./04_Long_Short_Term_Memory/README.md) — Long Short-Term Memory networks
- [05 Gated Recurrent Unit](./05_Gated_Recurrent_Unit/README.md) — Gated Recurrent Unit networks
- [06 Advanced RNN Architectures](./06_Advanced_RNN_Architectures/README.md) — Advanced recurrent network variants
- [07 Sequence to Sequence](./07_Sequence_to_Sequence/README.md) — Sequence-to-sequence learning and decoding
- [08 Attention Mechanisms](./08_Attention_Mechanisms/README.md) — Attention mechanisms for recurrent sequence models
- [09 Time Series Forecasting](./09_Time_Series_Forecasting/README.md) — Recurrent models for temporal forecasting
- [10 NLP Applications](./10_NLP_Applications/README.md) — Natural language processing with recurrent models
- [11 Comparative Studies](./11_Comparative_Studies/README.md) — Controlled architecture comparisons
- [12 Optimization and Regularization](./12_Optimization_and_Regularization/README.md) — Training stability, optimization, and regularization
- [13 Research and Projects](./13_Research_and_Projects/README.md) — End-to-end applied recurrent learning projects
- [14 Datasets](./14_Datasets/README.md) — Dataset selection and preparation
- [15 Research Notes](./15_Research_Notes/README.md) — Research literature and notes

## Core recurrent computation

A recurrent model reads an ordered sequence one step at a time. At step t it combines the current input x_t with the previous hidden state h_(t-1), using shared parameters:

```text
h_t = f(W_xh x_t + W_hh h_(t-1) + b_h)
y_t = g(W_hy h_t + b_y)
```

```mermaid
flowchart LR
 X1[x1] --> R1[Recurrent cell]
 H0[h0] --> R1
 R1 --> H1[h1]
 X2[x2] --> R2[Recurrent cell]
 H1 --> R2
 R2 --> H2[h2]
 X3[x3] --> R3[Recurrent cell]
 H2 --> R3
 R3 --> H3[h3]
 H3 --> O[Prediction head]
```

## Model-family comparison

| Family | Main mechanism | Memory/state | Typical strength | Main limitation |
|---|---|---|---|---|
| Vanilla RNN | Repeated recurrent transformation | Hidden state | Simple baseline | Long-range gradient instability |
| LSTM | Forget, input, output gates | Hidden + cell state | Controlled long-term memory | More parameters and compute |
| GRU | Reset and update gates | Hidden state | Efficient gated recurrence | Less explicit memory separation |
| Bidirectional | Forward + reverse passes | Two directional states | Uses both-side context | Not causal for streaming |
| Seq2Seq | Encoder conditions decoder | Encoder/decoder states | Different input/output lengths | Autoregressive decoding cost |
| Attention RNN | Weighted access to encoder states | State + context | Flexible input alignment | Extra per-step attention cost |

## Documentation standard

Every main section README compares its contained topics/models. Every topic folder README includes a labeled Mermaid architecture, purpose, step-by-step operation, equations where appropriate, tensor/data flow, strengths, limitations, and comparison with related methods. Code and results are added only when implemented and verified.

## Recommended study order
1. RNN concepts and fundamentals.
2. Vanilla RNN, then LSTM and GRU.
3. Advanced recurrent designs, sequence-to-sequence, and attention.
4. Time-series and NLP applications.
5. Controlled comparisons and research projects.

## Reproducibility checklist
Record dataset source and license, split strategy, preprocessing fit scope, sequence/window length, random seed, model dimensions, optimizer, learning rate, batch size, loss, metrics, stopping rule, and software versions. For forecasting, preserve temporal order and prevent future-data leakage.

## Environment

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

This repository is an evolving academic resource. Diagrams and equations describe the intended computation; experimental claims must be supported by actual runs and cited sources.
