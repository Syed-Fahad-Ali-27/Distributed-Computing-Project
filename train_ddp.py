import argparse
import json
import os
import time
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from model import SimpleCNN, get_datasets, evaluate, set_seed


def timed_allreduce_hook(state: dict, bucket: dist.GradBucket) -> torch.futures.Future[torch.Tensor]:
    """
    DDP communication hook that averages gradients via All-Reduce while
    measuring the wall-clock time spent in gradient synchronization.
    """
    tensor = bucket.buffer()
    tensor.div_(state["world_size"])
    start = time.perf_counter()

    fut = dist.all_reduce(tensor, op=dist.ReduceOp.SUM, async_op=True).get_future()

    def callback(f):
        state["comm_time"] += time.perf_counter() - start
        res = f.value()
        return res[0] if isinstance(res, list) else res

    return fut.then(callback)


def train_worker(rank: int, world_size: int, args):
    set_seed(42)
    torch.set_num_threads(args.threads)

    dist.init_process_group(
        backend="gloo",
        init_method=f"tcp://127.0.0.1:{args.port}",
        rank=rank,
        world_size=world_size,
    )

    train_set, test_set = get_datasets(subset_size=args.subset_size)
    sampler = DistributedSampler(
        train_set, num_replicas=world_size, rank=rank, shuffle=True, seed=42
    )

    local_batch_size = args.batch_size // world_size
    train_loader = DataLoader(
        train_set,
        batch_size=local_batch_size,
        sampler=sampler,
        shuffle=False,
        num_workers=0,
    )
    test_loader = DataLoader(test_set, batch_size=128, shuffle=False, num_workers=0)

    model = SimpleCNN()
    ddp_model = DDP(model)

    comm_state = {"world_size": world_size, "comm_time": 0.0}
    ddp_model.register_comm_hook(state=comm_state, hook=timed_allreduce_hook)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(ddp_model.parameters(), lr=args.lr, momentum=0.9)

    if rank == 0:
        history = {
            "mode": "ddp",
            "world_size": world_size,
            "threads_per_process": args.threads,
            "batch_size_global": args.batch_size,
            "epoch_times": [],
            "train_losses": [],
            "test_accuracies": [],
            "comm_times": [],
        }
        print(
            f"Starting PyTorch DDP | world_size={world_size} | "
            f"local_batch={local_batch_size} | threads/proc={args.threads}"
        )

    for epoch in range(args.epochs):
        sampler.set_epoch(epoch)
        ddp_model.train()
        comm_state["comm_time"] = 0.0

        # Synchronize all workers before starting the epoch timer
        dist.barrier()
        start_time = time.perf_counter()

        running_loss = 0.0
        for images, labels in train_loader:
            optimizer.zero_grad()
            outputs = ddp_model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

        # Wait for all workers (captures straggler latency accurately)
        dist.barrier()
        epoch_time = time.perf_counter() - start_time

        # Aggregate true global average loss and average communication time across ranks
        metrics = torch.tensor([running_loss / len(train_loader), comm_state["comm_time"]])
        dist.all_reduce(metrics, op=dist.ReduceOp.SUM)
        avg_loss = (metrics[0] / world_size).item()
        avg_comm_time = (metrics[1] / world_size).item()

        if rank == 0:
            acc = evaluate(ddp_model.module, test_loader)
            history["epoch_times"].append(epoch_time)
            history["train_losses"].append(avg_loss)
            history["test_accuracies"].append(acc)
            history["comm_times"].append(avg_comm_time)
            comm_pct = (avg_comm_time / epoch_time) * 100.0
            print(
                f"Epoch [{epoch+1}/{args.epochs}] | Time: {epoch_time:.2f}s | "
                f"Comm: {avg_comm_time:.2f}s ({comm_pct:.1f}%) | "
                f"Loss: {avg_loss:.4f} | Acc: {acc:.2f}%"
            )

    if rank == 0:
        os.makedirs("results", exist_ok=True)
        out_path = f"results/ddp_ws{world_size}.json"
        with open(out_path, "w") as f:
            json.dump(history, f, indent=2)
        print(f"Saved results to {out_path}")

    dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description="Distributed CPU Training with PyTorch DDP")
    parser.add_argument("--world_size", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=64, help="Global batch size")
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--threads", type=int, default=1, help="CPU threads per process")
    parser.add_argument("--subset_size", type=int, default=10000)
    parser.add_argument("--port", type=int, default=29500)
    args = parser.parse_args()

    if args.batch_size % args.world_size != 0:
        raise ValueError("Global batch_size must be divisible by world_size.")

    # Ensure dataset exists before spawning multiple processes
    get_datasets(subset_size=args.subset_size)

    mp.spawn(train_worker, args=(args.world_size, args), nprocs=args.world_size, join=True)


if __name__ == "__main__":
    main()