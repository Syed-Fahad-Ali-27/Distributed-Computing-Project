import argparse
import json
import os
import time
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from model import SimpleCNN, get_datasets, evaluate, set_seed


def flatten_grads(model: nn.Module) -> torch.Tensor:
    """Pack all parameter gradients into a single contiguous 1D tensor."""
    grads = [
        p.grad.view(-1) if p.grad is not None else torch.zeros_like(p.data).view(-1)
        for p in model.parameters()
    ]
    return torch.cat(grads).contiguous()


def unflatten_grads(model: nn.Module, flat_grad: torch.Tensor):
    """Copy synchronized 1D tensor back into each parameter's .grad buffer."""
    offset = 0
    for p in model.parameters():
        numel = p.numel()
        if p.grad is not None:
            p.grad.copy_(flat_grad[offset : offset + numel].view_as(p.grad))
        offset += numel


def sync_parameter_server(model: nn.Module, rank: int, world_size: int):
    """
    Manual Parameter Server synchronization (Rank 0 acts as server + worker).
    Workers 1..W-1 send gradients to Rank 0; Rank 0 averages and sends back.
    """
    if world_size == 1:
        return

    flat_grad = flatten_grads(model)

    if rank == 0:
        recv_buf = torch.empty_like(flat_grad)
        for src in range(1, world_size):
            dist.recv(recv_buf, src=src, tag=100)
            flat_grad.add_(recv_buf)

        flat_grad.div_(world_size)

        for dst in range(1, world_size):
            dist.send(flat_grad, dst=dst, tag=200)
    else:
        dist.send(flat_grad, dst=0, tag=100)
        dist.recv(flat_grad, src=0, tag=200)

    unflatten_grads(model, flat_grad)


def sync_ring_allreduce(model: nn.Module, rank: int, world_size: int):
    """
    Manual Ring All-Reduce synchronization (Scatter-Reduce + All-Gather)
    using non-blocking isend/irecv to prevent deadlocks.
    """
    if world_size == 1:
        return

    flat_grad = flatten_grads(model)
    orig_len = flat_grad.numel()

    # Pad so tensor length is divisible by world_size
    pad = (world_size - (orig_len % world_size)) % world_size
    if pad > 0:
        flat_grad = torch.cat([flat_grad, torch.zeros(pad, dtype=flat_grad.dtype)])

    chunk_size = flat_grad.numel() // world_size
    chunks = [
        flat_grad[i * chunk_size : (i + 1) * chunk_size].contiguous().clone()
        for i in range(world_size)
    ]
    recv_buf = torch.empty(chunk_size, dtype=flat_grad.dtype)

    next_rank = (rank + 1) % world_size
    prev_rank = (rank - 1) % world_size

    # Phase 1: Scatter-Reduce (W - 1 steps)
    for step in range(world_size - 1):
        send_idx = (rank - step) % world_size
        recv_idx = (rank - step - 1) % world_size
        tag = 1000 + step

        send_req = dist.isend(chunks[send_idx], dst=next_rank, tag=tag)
        recv_req = dist.irecv(recv_buf, src=prev_rank, tag=tag)
        recv_req.wait()
        send_req.wait()

        chunks[recv_idx].add_(recv_buf)

    # Phase 2: All-Gather (W - 1 steps)
    for step in range(world_size - 1):
        send_idx = (rank + 1 - step) % world_size
        recv_idx = (rank - step) % world_size
        tag = 2000 + step

        send_req = dist.isend(chunks[send_idx], dst=next_rank, tag=tag)
        recv_req = dist.irecv(recv_buf, src=prev_rank, tag=tag)
        recv_req.wait()
        send_req.wait()

        chunks[recv_idx].copy_(recv_buf)

    synced_flat = torch.cat(chunks)[:orig_len]
    synced_flat.div_(world_size)
    unflatten_grads(model, synced_flat)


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

    # Ensure identical initial weights across all workers (DDP does this automatically)
    for p in model.parameters():
        dist.broadcast(p.data, src=0)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9)
    sync_fn = sync_parameter_server if args.mode == "ps" else sync_ring_allreduce

    if rank == 0:
        history = {
            "mode": args.mode,
            "world_size": world_size,
            "threads_per_process": args.threads,
            "batch_size_global": args.batch_size,
            "epoch_times": [],
            "train_losses": [],
            "test_accuracies": [],
            "comm_times": [],
        }
        print(
            f"Starting Manual {args.mode.upper()} | world_size={world_size} | "
            f"local_batch={local_batch_size} | threads/proc={args.threads}"
        )

    for epoch in range(args.epochs):
        sampler.set_epoch(epoch)
        model.train()

        dist.barrier()
        start_time = time.perf_counter()

        running_loss = 0.0
        epoch_comm_time = 0.0

        for images, labels in train_loader:
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()

            # Manual gradient synchronization (no computation-communication overlap)
            t_comm = time.perf_counter()
            sync_fn(model, rank, world_size)
            epoch_comm_time += time.perf_counter() - t_comm

            optimizer.step()
            running_loss += loss.item()

        dist.barrier()
        epoch_time = time.perf_counter() - start_time

        metrics = torch.tensor([running_loss / len(train_loader), epoch_comm_time])
        dist.all_reduce(metrics, op=dist.ReduceOp.SUM)
        avg_loss = (metrics[0] / world_size).item()
        avg_comm_time = (metrics[1] / world_size).item()

        if rank == 0:
            acc = evaluate(model, test_loader)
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
        out_path = f"results/{args.mode}_ws{world_size}.json"
        with open(out_path, "w") as f:
            json.dump(history, f, indent=2)
        print(f"Saved results to {out_path}")

    dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description="Manual Gradient Sync: Parameter Server & Ring All-Reduce")
    parser.add_argument("--mode", type=str, choices=["ps", "ring"], required=True)
    parser.add_argument("--world_size", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=64, help="Global batch size")
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--threads", type=int, default=1, help="CPU threads per process")
    parser.add_argument("--subset_size", type=int, default=10000)
    parser.add_argument("--port", type=int, default=29501)
    args = parser.parse_args()

    if args.batch_size % args.world_size != 0:
        raise ValueError("Global batch_size must be divisible by world_size.")

    get_datasets(subset_size=args.subset_size)
    mp.spawn(train_worker, args=(args.world_size, args), nprocs=args.world_size, join=True)


if __name__ == "__main__":
    main()