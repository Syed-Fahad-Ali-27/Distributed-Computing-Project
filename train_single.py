import argparse
import json
import os
import time
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from model import SimpleCNN, get_datasets, evaluate, set_seed


def main():
    parser = argparse.ArgumentParser(description="Baseline Single-Process CPU Training")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--threads", type=int, default=1, help="CPU threads per process")
    parser.add_argument("--subset_size", type=int, default=10000)
    args = parser.parse_args()

    set_seed(42)
    torch.set_num_threads(args.threads)

    train_set, test_set = get_datasets(subset_size=args.subset_size)
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, num_workers=0)
    test_loader = DataLoader(test_set, batch_size=128, shuffle=False, num_workers=0)

    model = SimpleCNN()
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9)

    history = {
        "mode": "single",
        "world_size": 1,
        "threads_per_process": args.threads,
        "batch_size_global": args.batch_size,
        "epoch_times": [],
        "train_losses": [],
        "test_accuracies": [],
        "comm_times": [],  # 0.0 for single-process baseline
    }

    print(f"Starting Single-Process Baseline | threads={args.threads} | epochs={args.epochs}")
    for epoch in range(args.epochs):
        model.train()
        start_time = time.perf_counter()
        running_loss = 0.0

        for images, labels in train_loader:
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

        epoch_time = time.perf_counter() - start_time
        avg_loss = running_loss / len(train_loader)
        acc = evaluate(model, test_loader)

        history["epoch_times"].append(epoch_time)
        history["train_losses"].append(avg_loss)
        history["test_accuracies"].append(acc)
        history["comm_times"].append(0.0)

        print(f"Epoch [{epoch+1}/{args.epochs}] | Time: {epoch_time:.2f}s | Loss: {avg_loss:.4f} | Acc: {acc:.2f}%")

    os.makedirs("results", exist_ok=True)
    out_path = "results/single_ws1.json"
    with open(out_path, "w") as f:
        json.dump(history, f, indent=2)
    print(f"Saved results to {out_path}")


if __name__ == "__main__":
    main()