"""ফল সংরক্ষণ হেলপার — পরীক্ষার ফলাফল JSON/CSV-তে লিখে রাখা, যাতে পরে তুলনা ও রিপোর্ট করা যায়।
রিপ্রোডিউসিবিলিটির জন্য seed ও সেটিংসও ফলের সাথে সংরক্ষণ করা হয় (README-র checklist অনুযায়ী)।
ব্যবহার: from save_results import save_result
"""
import csv
import json
import platform
import time
from pathlib import Path

import torch

RESULTS_DIR = Path(__file__).parent

def save_result(name, metrics, config):
    """name: পরীক্ষার নাম, metrics: dict (acc, loss...), config: dict (hidden, lr, seed...)"""
    record = {
        "name": name, "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "config": config, "metrics": metrics,
        "torch": torch.__version__, "python": platform.python_version(),
    }
    (RESULTS_DIR / f"{name}.json").write_text(json.dumps(record, ensure_ascii=False, indent=2))
    csv_path = RESULTS_DIR / "summary.csv"
    new = not csv_path.exists()
    with open(csv_path, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["name", "time", "config", "metrics"])
        w.writerow([name, record["time"], json.dumps(config), json.dumps(metrics)])
    return record

if __name__ == "__main__":
    print(save_result("demo_run", {"acc": 0.95}, {"hidden": 32, "lr": 1e-2, "seed": 0}))
