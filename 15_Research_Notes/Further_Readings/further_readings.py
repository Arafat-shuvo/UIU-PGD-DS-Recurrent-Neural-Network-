"""Further Readings — বিষয়ভিত্তিক পাঠ-তালিকা (পড়ার আগে লিংক/সাইটেশন নিজে যাচাই করে নিন)।
চালালে বিষয় অনুযায়ী সাজানো তালিকা প্রিন্ট হবে; তালিকায় নতুন এন্ট্রি যোগ করা সহজ।
"""
from dataclasses import dataclass

@dataclass
class Reading:
    topic: str
    authors: str
    year: int
    title: str

READINGS = [
    Reading("LSTM", "Hochreiter & Schmidhuber", 1997, "Long Short-Term Memory"),
    Reading("LSTM", "Greff et al.", 2017, "LSTM: A Search Space Odyssey"),
    Reading("GRU", "Cho et al.", 2014, "Learning Phrase Representations using RNN Encoder-Decoder for Statistical Machine Translation"),
    Reading("GRU", "Chung et al.", 2014, "Empirical Evaluation of Gated Recurrent Neural Networks on Sequence Modeling"),
    Reading("Training", "Pascanu, Mikolov & Bengio", 2013, "On the difficulty of training recurrent neural networks"),
    Reading("Seq2Seq", "Sutskever, Vinyals & Le", 2014, "Sequence to Sequence Learning with Neural Networks"),
    Reading("Attention", "Bahdanau, Cho & Bengio", 2014, "Neural Machine Translation by Jointly Learning to Align and Translate"),
    Reading("Attention", "Luong, Pham & Manning", 2015, "Effective Approaches to Attention-based Neural Machine Translation"),
    Reading("Attention", "Vaswani et al.", 2017, "Attention Is All You Need"),
    Reading("Bidirectional", "Schuster & Paliwal", 1997, "Bidirectional recurrent neural networks"),
    Reading("Regularization", "Gal & Ghahramani", 2016, "A Theoretically Grounded Application of Dropout in Recurrent Neural Networks"),
    Reading("Variants", "Li et al.", 2018, "Independently Recurrent Neural Network (IndRNN)"),
    Reading("Variants", "Bradbury et al.", 2016, "Quasi-Recurrent Neural Networks"),
    Reading("Variants", "Lei et al.", 2017, "Simple Recurrent Units for Highly Parallelizable Recurrence"),
]

for topic in sorted({r.topic for r in READINGS}):
    print(f"\n[{topic}]")
    for r in READINGS:
        if r.topic == topic:
            print(f"  - {r.authors} ({r.year}). {r.title}")
