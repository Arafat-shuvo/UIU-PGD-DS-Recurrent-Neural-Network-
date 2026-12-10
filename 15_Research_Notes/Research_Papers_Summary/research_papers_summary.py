"""Research Papers Summary — পেপার-সারাংশ নোট রাখার টেমপ্লেট (dataclass) + সারাংশ-টেবিল ও Markdown এক্সপোর্ট।
নিজের পড়া পেপার যোগ করে `python research_papers_summary.py` চালালে Markdown টেবিল পাবেন।
"""
from dataclasses import dataclass, field

@dataclass
class PaperNote:
    title: str
    year: int
    problem: str                      # কোন সমস্যা সমাধান করে?
    idea: str                         # মূল ধারণা এক বাক্যে
    strengths: list = field(default_factory=list)
    limitations: list = field(default_factory=list)
    reproduced: bool = False          # নিজে কোডে চালিয়ে দেখেছেন কিনা

notes = [
    PaperNote("Long Short-Term Memory", 1997,
              "সাধারণ RNN-এ দীর্ঘ-নির্ভরতায় গ্রেডিয়েন্ট হারিয়ে যায়",
              "গেট-নিয়ন্ত্রিত cell state-এ যোগাত্মক আপডেট",
              ["দীর্ঘ স্মৃতি"], ["বেশি প্যারামিটার"], reproduced=True),
    PaperNote("Neural Machine Translation by Jointly Learning to Align and Translate", 2014,
              "একটিমাত্র context vector লম্বা বাক্যে বাধা",
              "প্রতি ধাপে ইনপুটের ওজনযুক্ত গড় (attention)",
              ["সারিবদ্ধতা শেখে"], ["ধাপপিছু অতিরিক্ত খরচ"], reproduced=True),
]

print("| পেপার | বছর | সমস্যা | মূল ধারণা | নিজে চালিয়েছি? |")
print("|---|---|---|---|---|")
for n in notes:
    print(f"| {n.title} | {n.year} | {n.problem} | {n.idea} | {'হ্যাঁ' if n.reproduced else 'না'} |")
