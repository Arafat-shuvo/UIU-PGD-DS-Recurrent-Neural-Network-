"""Text ডেটাসেট প্রস্তুতি — টোকেনাইজ, vocabulary, padding collate, DataLoader।
ছোট উদাহরণ-টেক্সট দিয়ে; আসল ডেটাসেট (যেমন IMDB) এলে `texts, labels` বদলালেই চলবে।
"""
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset, DataLoader

texts = ["i love this movie", "this film is terrible", "what a great story", "i hate the ending", "great acting"]
labels = [1, 0, 1, 0, 1]

def tokenize(s):
    return s.lower().split()                              # সরল টোকেনাইজার (স্পেস দিয়ে ভাগ)

def build_vocab(texts, min_freq=1):
    counts = {}
    for s in texts:
        for w in tokenize(s):
            counts[w] = counts.get(w, 0) + 1
    vocab = {"<pad>": 0, "<unk>": 1}                      # ০ = padding, ১ = অজানা শব্দ
    for w, c in sorted(counts.items()):
        if c >= min_freq:
            vocab[w] = len(vocab)
    return vocab

class TextDataset(Dataset):
    def __init__(self, texts, labels, vocab):
        self.data = [(torch.tensor([vocab.get(w, 1) for w in tokenize(t)]), l) for t, l in zip(texts, labels)]
    def __len__(self):
        return len(self.data)
    def __getitem__(self, i):
        return self.data[i]

def collate(batch):                                       # ব্যাচের সবচেয়ে লম্বা বাক্যের সমান করে padding
    seqs, labs = zip(*batch)
    lengths = torch.tensor([len(s) for s in seqs])
    return pad_sequence(seqs, batch_first=True, padding_value=0), lengths, torch.tensor(labs)

vocab = build_vocab(texts)
loader = DataLoader(TextDataset(texts, labels, vocab), batch_size=3, collate_fn=collate)
x, lengths, y = next(iter(loader))
print("vocab আকার:", len(vocab))
print("padded ব্যাচ:\n", x, "\nদৈর্ঘ্য:", lengths.tolist(), "লেবেল:", y.tolist())
