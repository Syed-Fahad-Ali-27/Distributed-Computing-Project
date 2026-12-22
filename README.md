# Distributed Deep Learning on Multi-Core CPU (PyTorch DDP, Parameter Server & Ring All-Reduce)

Course: Distributed Computing and Storage Architectures (2026–2027)  
Group Members: <Add 4 Student Names Here>

## Project Structure
- `model.py`: Shared 4-layer CNN (`SimpleCNN`), CIFAR-10 loader (10,000 train / 2,000 test subset), seed utility, and evaluation function.
- `train_single.py`: Single-process CPU baseline.
- `train_ddp.py`: Multi-process CPU training using PyTorch `DistributedDataParallel` (`gloo` backend) with a communication timing hook.
- `train_ring_ps.py`: Manual gradient synchronization without `DDP` wrapper, supporting `--mode ps` (Parameter Server) and `--mode ring` (Ring All-Reduce).
- `plot_results.py`: Generates Loss/Accuracy plots, Epoch Time & Speedup breakdown plots, and the performance comparison table from `results/*.json`.

## Setup Instructions (Windows / Linux, CPU-Only)
1. Create and activate a virtual environment:
   ```bash
   python -m venv venv
   # Windows PowerShell:
   .\venv\Scripts\Activate.ps1
   # Linux/macOS:
   source venv/bin/activate
   ```
2. Install dependencies:
   ```bash
   pip install torch torchvision --index-url [https://download.pytorch.org/whl/cpu](https://download.pytorch.org/whl/cpu)
   pip install matplotlib
   ```

## Commands to Reproduce Results
All experiments use strong scaling (global batch size = 64), `lr = 0.01`, `epochs = 3`, and `--threads 1` per process to avoid CPU thread oversubscription.

```bash
# 1. Baseline (1 process)
python train_single.py --epochs 3 --threads 1

# 2. PyTorch DDP (2 and 4 processes)
python train_ddp.py --world_size 2 --epochs 3 --threads 1
python train_ddp.py --world_size 4 --epochs 3 --threads 1

# 3. Manual Parameter Server (2 and 4 processes)
python train_ring_ps.py --mode ps --world_size 2 --epochs 3 --threads 1
python train_ring_ps.py --mode ps --world_size 4 --epochs 3 --threads 1

# 4. Manual Ring All-Reduce (2 and 4 processes)
python train_ring_ps.py --mode ring --world_size 2 --epochs 3 --threads 1
python train_ring_ps.py --mode ring --world_size 4 --epochs 3 --threads 1

# 5. Generate plots and comparison table
python plot_results.py
```

## Outputs
- JSON metrics are saved in `results/`.
- Generated figures are saved in `results/plots/` (`loss_vs_epochs.png`, `accuracy_vs_epochs.png`, `performance_breakdown.png`).