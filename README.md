# UIU PGD in Data Science — Recurrent Neural Networks

An academic learning and implementation repository for Recurrent Neural Networks (RNNs), developed alongside the PGD in Data Science coursework at United International University (UIU).

## Repository roadmap

| Section | Coverage |
|---|---|
| [01_Introduction_to_RNN](./01_Introduction_to_RNN/) | Introduces sequential data, recurrent computation, core RNN concepts, architecture, and applications. |
| [02_RNN_Fundamentals](./02_RNN_Fundamentals/) | Covers hidden states, forward propagation, BPTT, and gradient problems. |
| [03_Vanilla_RNN](./03_Vanilla_RNN/) | Studies vanilla RNN equations, diagrams, implementations, and experiments. |
| [04_Long_Short_Term_Memory](./04_Long_Short_Term_Memory/) | Explains LSTM memory cells, gates, equations, implementations, and experiments. |
| [05_Gated_Recurrent_Unit](./05_Gated_Recurrent_Unit/) | Covers GRU gates, equations, implementations, and experiments. |
| [06_Advanced_RNN_Architectures](./06_Advanced_RNN_Architectures/) | Explores bidirectional, stacked/deep, peephole, independently recurrent, and quasi-recurrent variants. |
| [07_Sequence_to_Sequence](./07_Sequence_to_Sequence/) | Covers recurrent encoder-decoder models, teacher forcing, and decoding. |
| [08_Attention_Mechanisms](./08_Attention_Mechanisms/) | Studies attention with recurrent encoder-decoder models. |
| [09_Time_Series_Forecasting](./09_Time_Series_Forecasting/) | Applies recurrent models to univariate and multivariate forecasting. |
| [10_NLP_Applications](./10_NLP_Applications/) | Demonstrates recurrent models in NLP tasks. |
| [11_Comparative_Studies](./11_Comparative_Studies/) | Compares recurrent architectures under controlled evaluation. |
| [12_Optimization_and_Regularization](./12_Optimization_and_Regularization/) | Studies optimizers, learning rates, clipping, dropout, and initialization. |
| [13_Research_and_Projects](./13_Research_and_Projects/) | Contains end-to-end applied recurrent-network projects. |
| [14_Datasets](./14_Datasets/) | Documents dataset sources, licenses, preprocessing, and split strategies. |
| [15_Research_Notes](./15_Research_Notes/) | Collects paper summaries, references, and further reading. |

## Learning objectives
- Understand recurrent computation and sequential data.
- Derive hidden-state updates, gates, and sequence losses.
- Understand backpropagation through time and gradient instability.
- Implement models using NumPy and PyTorch.
- Compare RNN, LSTM, and GRU with reproducible experiments.
- Apply recurrent models to time-series and NLP tasks.

## Suggested learning path
1. Fundamentals (Sections 01–02).
2. Vanilla RNN, LSTM, and GRU (Sections 03–05).
3. Advanced variants, Seq2Seq, and attention (Sections 06–08).
4. Applications, comparisons, and research projects (Sections 09–15).

## Standard architecture-study checklist
- [ ] Overview, use cases, and input/output tensor shapes.
- [ ] Labeled architecture diagram.
- [ ] Mathematical formulation and symbol definitions.
- [ ] NumPy implementation where practical.
- [ ] PyTorch implementation, training, and evaluation.
- [ ] Experiment configuration, metrics, and observations.
- [ ] Original papers and external sources cited.

## Experimental guidelines
Document dataset provenance, preprocessing, split strategy, random seeds, sequence length, hidden size, number of layers, optimizer, learning rate, batch size, stopping criterion, and metrics. Prevent data leakage, particularly in time-series scaling and window generation. Do not report benchmark results until experiments have actually been run.

## Setup
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

This is an evolving learning resource. Empty folders are placeholders for future notes, diagrams, code, notebooks, and results.
