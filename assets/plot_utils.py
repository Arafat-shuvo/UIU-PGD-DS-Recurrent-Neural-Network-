"""প্লট হেলপার — training curve, পূর্বাভাস বনাম আসল মান, attention heatmap।
ছবি assets/ ফোল্ডারে সংরক্ষিত হয় (README-তে ব্যবহার করা যাবে)।
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")                    # স্ক্রিন ছাড়াই ছবি সেভ করার জন্য
import matplotlib.pyplot as plt

OUT = Path(__file__).parent

def plot_loss(train_losses, val_losses=None, name="loss_curve.png"):
    plt.figure(figsize=(6, 4))
    plt.plot(train_losses, label="train")
    if val_losses is not None:
        plt.plot(val_losses, label="val")
    plt.xlabel("epoch"); plt.ylabel("loss"); plt.legend(); plt.tight_layout()
    plt.savefig(OUT / name, dpi=120); plt.close()

def plot_forecast(actual, predicted, name="forecast.png"):
    plt.figure(figsize=(7, 4))
    plt.plot(actual, label="actual"); plt.plot(predicted, "--", label="forecast")
    plt.legend(); plt.tight_layout(); plt.savefig(OUT / name, dpi=120); plt.close()

def plot_attention(weights, name="attention.png"):
    """weights: (আউটপুট-ধাপ, ইনপুট-ধাপ) 2D অ্যারে"""
    plt.figure(figsize=(4, 4))
    plt.imshow(weights, cmap="viridis"); plt.colorbar()
    plt.xlabel("input step"); plt.ylabel("output step"); plt.tight_layout()
    plt.savefig(OUT / name, dpi=120); plt.close()

if __name__ == "__main__":
    import numpy as np
    plot_loss(list(np.exp(-np.linspace(0, 3, 30))))
    plot_attention(np.eye(5)[::-1])
    print("ছবি সংরক্ষিত:", [p.name for p in OUT.glob("*.png")])
