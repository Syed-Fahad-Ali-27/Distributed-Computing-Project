import json
import os
import matplotlib.pyplot as plt
import numpy as np

RESULTS_DIR = "results"
PLOTS_DIR = os.path.join(RESULTS_DIR, "plots")
os.makedirs(PLOTS_DIR, exist_ok=True)

CONFIGS = [
    ("single_ws1.json", "1 proc (Baseline)", "#222222", "-", "o"),
    ("ddp_ws2.json", "2 procs (DDP)", "#1f77b4", "-", "s"),
    ("ddp_ws4.json", "4 procs (DDP)", "#0b4f8a", "--", "s"),
    ("ps_ws2.json", "2 procs (Manual PS)", "#d62728", ":", "^"),
    ("ps_ws4.json", "4 procs (Manual PS)", "#8c1515", "-.", "^"),
    ("ring_ws2.json", "2 procs (Manual Ring)", "#2ca02c", "--", "D"),
    ("ring_ws4.json", "4 procs (Manual Ring)", "#146b14", "-.", "D"),
]


def load_results():
    data = []
    for filename, label, color, ls, marker in CONFIGS:
        path = os.path.join(RESULTS_DIR, filename)
        if not os.path.exists(path):
            print(f"[WARNING] Missing {path}, skipping...")
            continue
        with open(path, "r") as f:
            rec = json.load(f)
        rec["label"] = label
        rec["color"] = color
        rec["ls"] = ls
        rec["marker"] = marker
        data.append(rec)
    return data


def print_performance_table(data):
    baseline = next((d for d in data if d["mode"] == "single"), None)
    t1 = float(np.mean(baseline["epoch_times"])) if baseline else None

    header = (
        f"| {'Configuration':<23} | {'Avg Epoch Time (s)':>18} | "
        f"{'Final Acc (%)':>13} | {'Speedup':>8} | {'Efficiency':>10} | {'Comm Overhead':>18} |"
    )
    sep = (
        f"|{'-'*25}|{'-'*20}|{'-'*15}|{'-'*10}|{'-'*12}|{'-'*20}|"
    )
    print("\n=== Performance Comparison Table (Markdown Ready) ===")
    print(header)
    print(sep)

    for d in data:
        avg_time = float(np.mean(d["epoch_times"]))
        avg_comm = float(np.mean(d["comm_times"]))
        comm_pct = (avg_comm / avg_time) * 100.0 if avg_time > 0 else 0.0
        final_acc = d["test_accuracies"][-1]
        ws = d["world_size"]

        speedup = (t1 / avg_time) if t1 else 1.0
        eff = (speedup / ws) * 100.0
        comm_str = f"{avg_comm:.2f}s ({comm_pct:.1f}%)"

        print(
            f"| {d['label']:<23} | {avg_time:>18.2f} | "
            f"{final_acc:>12.2f}% | {speedup:>7.2f}x | {eff:>9.1f}% | {comm_str:>18} |"
        )
    print()


def plot_loss_and_accuracy(data):
    # 1. Loss vs. Epochs
    plt.figure(figsize=(8, 5))
    for d in data:
        epochs = range(1, len(d["train_losses"]) + 1)
        plt.plot(
            epochs,
            d["train_losses"],
            label=d["label"],
            color=d["color"],
            linestyle=d["ls"],
            marker=d["marker"],
            linewidth=2,
            markersize=6,
            alpha=0.85,
        )
    plt.title("Training Loss vs. Epochs (CIFAR-10, 10k subset, CPU)", fontsize=12)
    plt.xlabel("Epoch", fontsize=11)
    plt.ylabel("Average Training Loss", fontsize=11)
    plt.xticks(range(1, len(data[0]["train_losses"]) + 1))
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend(fontsize=9)
    plt.tight_layout()
    loss_path = os.path.join(PLOTS_DIR, "loss_vs_epochs.png")
    plt.savefig(loss_path, dpi=300)
    plt.close()

    # 2. Accuracy vs. Epochs
    plt.figure(figsize=(8, 5))
    for d in data:
        epochs = range(1, len(d["test_accuracies"]) + 1)
        plt.plot(
            epochs,
            d["test_accuracies"],
            label=d["label"],
            color=d["color"],
            linestyle=d["ls"],
            marker=d["marker"],
            linewidth=2,
            markersize=6,
            alpha=0.85,
        )
    plt.title("Test Accuracy vs. Epochs (CIFAR-10, CPU)", fontsize=12)
    plt.xlabel("Epoch", fontsize=11)
    plt.ylabel("Test Accuracy (%)", fontsize=11)
    plt.xticks(range(1, len(data[0]["test_accuracies"]) + 1))
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend(fontsize=9)
    plt.tight_layout()
    acc_path = os.path.join(PLOTS_DIR, "accuracy_vs_epochs.png")
    plt.savefig(acc_path, dpi=300)
    plt.close()
    print(f"Saved: {loss_path}, {acc_path}")


def plot_performance_breakdown(data):
    labels = [d["label"] for d in data]
    avg_times = [float(np.mean(d["epoch_times"])) for d in data]
    avg_comms = [float(np.mean(d["comm_times"])) for d in data]
    avg_computes = [max(0.0, t - c) for t, c in zip(avg_times, avg_comms)]

    baseline = next((d for d in data if d["mode"] == "single"), None)
    t1 = float(np.mean(baseline["epoch_times"])) if baseline else avg_times[0]
    speedups = [t1 / t for t in avg_times]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    # Left: Stacked Bar (Compute vs Communication Time)
    x = np.arange(len(labels))
    ax1.bar(x, avg_computes, label="Compute / Non-Comm Time", color="#4c78a8")
    ax1.bar(x, avg_comms, bottom=avg_computes, label="Communication / Sync Time", color="#f58518")
    ax1.set_title("Average Epoch Time Breakdown", fontsize=12)
    ax1.set_ylabel("Time per Epoch (seconds)", fontsize=11)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=28, ha="right", fontsize=9)
    ax1.grid(axis="y", linestyle="--", alpha=0.5)
    ax1.legend()

    for i, total in enumerate(avg_times):
        ax1.text(i, total + 1.0, f"{total:.1f}s", ha="center", va="bottom", fontsize=8.5)

    # Right: Speedup Comparison
    bar_colors = [d["color"] for d in data]
    ax2.bar(x, speedups, color=bar_colors, alpha=0.85)
    ax2.axhline(1.0, color="gray", linestyle="--", linewidth=1, label="Baseline (1.0x)")
    ax2.set_title("Speedup vs. Single-Process Baseline", fontsize=12)
    ax2.set_ylabel("Speedup ($T_1 / T_p$)", fontsize=11)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=28, ha="right", fontsize=9)
    ax2.set_ylim(0, max(speedups) * 1.25)
    ax2.grid(axis="y", linestyle="--", alpha=0.5)

    for i, sp in enumerate(speedups):
        ax2.text(i, sp + 0.04, f"{sp:.2f}x", ha="center", va="bottom", fontsize=8.5)

    plt.tight_layout()
    perf_path = os.path.join(PLOTS_DIR, "performance_breakdown.png")
    plt.savefig(perf_path, dpi=300)
    plt.close()
    print(f"Saved: {perf_path}")


if __name__ == "__main__":
    results = load_results()
    if results:
        print_performance_table(results)
        plot_loss_and_accuracy(results)
        plot_performance_breakdown(results)