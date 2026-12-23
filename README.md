<h1 align="center">
  EWC-IA3: Adapter Geometry Determines Forgetting in Continual Parameter-Efficient Fine-Tuning
</h1>

<p align="center">
  <a href="https://arxiv.org/abs/2612.04849"><img src="https://img.shields.io/badge/arXiv-2612.04849-b31b1b.svg" alt="arXiv"></a>
</p>

<p align="center">
  <a href="https://aaai.org/conference/aaai/aaai-27/"><img src="https://img.shields.io/badge/AAAI-2027-1f5aa6.svg" alt="AAAI 2027"></a>
</p>

<p align="center">
  <a href="https://orcid.org/0009-0002-0883-3106">Xiaoyan Li</a><sup>1,2</sup>,
  <a href="https://scholar.google.it/citations?user=PnkoFQYAAAAJ&hl=en">Lanpei Li</a><sup>1,3</sup>,
  <a href="https://orcid.org/0000-0002-7937-4157">Massimo Coppola</a><sup>3</sup>,
  <a href="https://scholar.google.it/citations?user=rQLINtQAAAAJ&hl=en">Vincenzo Lomonaco</a><sup>2</sup>,
  <a href="https://scholar.google.it/citations?user=G-1jrFoAAAAJ&hl=en">Antonio Carta</a><sup>1</sup>
</p>

<p align="center">
  <sup>1</sup>University of Pisa &nbsp;&middot;&nbsp;
  <sup>2</sup>Luiss Guido Carli University &nbsp;&middot;&nbsp;
  <sup>3</sup>ISTI, National Research Council of Italy (CNR)
</p>

Official PyTorch implementation of **EWC-IA3**. The paper was accepted at the
[41st AAAI Conference on Artificial Intelligence (AAAI-27)](https://aaai.org/conference/aaai/aaai-27/).

## Overview

Continual parameter-efficient fine-tuning (PEFT) often mitigates forgetting by expanding prompts, routing modules, or subspace adapters across tasks. Our paper shows that adapter parameterization itself plays a primary role: pretrained Transformer representations exhibit a diagonal-dominant activation-space Fisher, which IA3's coordinate-wise scaling preserves. Building on this geometry, **EWC-IA3** adapts a frozen ViT-B/16 or CLIP ViT-B/16 backbone using a single shared IA3 adapter regularized with online diagonal Elastic Weight Consolidation (EWC).

**Key properties:**
- **Constant $O(P)$ adapter memory:** Maintains one shared IA3 adapter with $P$ parameters and one consolidated diagonal Fisher vector, with no replay buffer or task-specific modules.
- **Per-example Fisher in one backward pass:** Exploits IA3's multiplicative scaling to accumulate per-example Fisher scores directly from activation gradients during the standard backward pass, avoiding minibatch gradient cancellation.
- **Supports vision and vision-language continual learning:** Covers ViT-B/16 (with a nearest-class-mean head) and CLIP ViT-B/16 (with continual learning and zero-shot transfer evaluation), including Seq-IA3 ($\lambda = 0$) and Joint-IA3 (offline joint upper bound).

## Main Results

Each dataset is split by class into $T$ tasks, which are learned one after another. We report the final average accuracy $A_T$ ($\uparrow$), the average forgetting $F_T$ ($\downarrow$) and, for CLIP, the mean zero-shot accuracy $\mathrm{ZS}^*$ ($\uparrow$). All values are in % and averaged over three seeds (`42`, `43`, `44`). ImageNet-A-100 is the ImageNet-A benchmark of our paper, with the 100 most frequent classes. For other continual learning methods, see Tables 1 and 2 of our paper.

### ViT-B/16 (ImageNet-21k): Updated Table 1

These results update Table 1 of our paper. We re-ran its IA3 experiments with the image preprocessing of the [official code](https://github.com/yaoyz96/low-rank-cl) of [EWC-LoRA](https://arxiv.org/abs/2602.17559), so that all rows below use the same preprocessing: random crops, flips and resizing chosen for each dataset, and no normalization. The learning rate now follows a cosine schedule within each task.

We train the IA3 adapter in two ways:
- **Prototype loss** ([configs/table1](configs/table1)): cross-entropy over the cosine similarities between each image and the class prototypes (mean features) of its minibatch, as in our paper.
- **Linear head** ([configs/table1_linear](configs/table1_linear)): cross-entropy through a linear head over the current task's classes. The head is discarded after the task.

Both are evaluated with the nearest-class-mean head, as in our paper. For each task stream and training loss, we use the $\lambda$ (`ewc_lambda` in the configs) with the highest $A_T$ in a sweep over {1, 3, 10, 30, 100, 300, 1000} with seed 42.

Each cell gives $A_T$ ± sample standard deviation / $F_T$. Bold marks the best $A_T$ of each task stream. The EWC-LoRA row is taken from Table 1 of our paper.

| Method | ImageNet-R<br>($T=10$) | ImageNet-R<br>($T=100$) | ImageNet-A-100<br>($T=10$) | ImageNet-A-100<br>($T=50$) | CIFAR-100<br>($T=10$) | CIFAR-100<br>($T=50$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| EWC-IA3, prototype loss | **77.94&nbsp;±&nbsp;0.17** /&nbsp;5.38 | **77.17&nbsp;±&nbsp;0.10** /&nbsp;7.25 | **69.78&nbsp;±&nbsp;0.18** /&nbsp;7.92 | **69.89&nbsp;±&nbsp;0.39** /&nbsp;11.12 | **90.80&nbsp;±&nbsp;0.06** /&nbsp;5.10 | **89.63&nbsp;±&nbsp;0.12** /&nbsp;6.27 |
| EWC-IA3, linear head | 76.05&nbsp;±&nbsp;0.11 /&nbsp;6.96 | 73.89&nbsp;±&nbsp;0.28 /&nbsp;10.23 | 65.11&nbsp;±&nbsp;0.79 /&nbsp;11.50 | 63.57&nbsp;±&nbsp;0.62 /&nbsp;12.06 | 89.37&nbsp;±&nbsp;0.19 /&nbsp;5.49 | 87.52&nbsp;±&nbsp;0.30 /&nbsp;6.56 |
| Seq-IA3, prototype loss | 74.29&nbsp;±&nbsp;0.18 /&nbsp;13.92 | 73.79&nbsp;±&nbsp;0.21 /&nbsp;14.68 | 67.60&nbsp;±&nbsp;1.21 /&nbsp;16.08 | 67.11&nbsp;±&nbsp;0.58 /&nbsp;19.60 | 88.38&nbsp;±&nbsp;0.07 /&nbsp;10.49 | 88.02&nbsp;±&nbsp;0.15 /&nbsp;9.36 |
| Seq-IA3, linear head | 75.65&nbsp;±&nbsp;0.09 /&nbsp;8.25 | 70.18&nbsp;±&nbsp;0.33 /&nbsp;16.54 | 63.42&nbsp;±&nbsp;0.47 /&nbsp;14.52 | 57.44&nbsp;±&nbsp;1.30 /&nbsp;23.51 | 87.99&nbsp;±&nbsp;0.06 /&nbsp;8.58 | 82.80&nbsp;±&nbsp;0.46 /&nbsp;13.90 |
| EWC-LoRA (baseline) | 71.42 /&nbsp;4.27 | 63.86 /&nbsp;9.97 | 63.19 /&nbsp;8.14 | 60.26 /&nbsp;13.62 | 88.36 /&nbsp;4.51 | 85.53 /&nbsp;5.86 |

Table 1 of our paper reports IA3 results obtained with other settings: ImageNet normalization, milder random crops with color jitter, a constant learning rate and, in most cases, another $\lambda$. To reproduce them, use [release v1.0.0](https://github.com/atlas-luiss/EWC-IA3/releases/tag/v1.0.0) and its README.

### CLIP ViT-B/16: Table 2

These are the IA3 results of Table 2 of our paper. EWC-IA3 values are given as mean ± sample standard deviation. Bold marks where EWC-IA3 improves on Seq-IA3; Joint-IA3 is the offline upper bound.

| Task Stream | Method | $A_T$ $\uparrow$ | $F_T$ $\downarrow$ | $\mathrm{ZS}^*$ $\uparrow$ |
| :--- | :--- | :---: | :---: | :---: |
| CIFAR-100 ($T=10$) | Seq-IA3 | 79.94 | 9.70 | 68.40 |
| | Joint-IA3 | 87.39 | — | 67.39 |
| | **EWC-IA3** | **80.15 ± 0.29** | **8.55 ± 0.41** | 68.22 ± 0.17 |
| ImageNet-R ($T=10$) | Seq-IA3 | 81.32 | 6.37 | 68.36 |
| | Joint-IA3 | 85.80 | — | 69.40 |
| | **EWC-IA3** | **82.77 ± 0.14** | **4.17 ± 0.10** | **69.64 ± 0.09** |
| ImageNet-A-100 ($T=10$) | Seq-IA3 | 67.74 | 8.85 | 68.91 |
| | Joint-IA3 | 73.71 | — | 69.22 |
| | **EWC-IA3** | **67.95 ± 0.27** | **8.48 ± 0.09** | **69.01 ± 0.15** |

<sup>*</sup>Mean zero-shot transfer accuracy across five held-out datasets: Food-101, Oxford-IIIT Pets, Flowers-102, DTD, and Stanford Cars.

## Installation

Tested with Python 3.12 and PyTorch 2.8.0 (CUDA 12.8) on a single NVIDIA A100 (64 GB) GPU; a run needs up to 19 GB of GPU memory. The pinned dependencies in [requirements.txt](requirements.txt) support Python 3.11–3.13 (`git` is required to install OpenAI CLIP):

```bash
git clone https://github.com/atlas-luiss/EWC-IA3.git
cd EWC-IA3
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Run all commands below from the repository root.

## Data and Checkpoint Preparation

Download the pretrained ViT-B/16 checkpoint and prepare the benchmark datasets:

```bash
python scripts/download_checkpoint.py        # ViT-B/16 ImageNet-21k weights (~400 MB)
python scripts/prepare_data.py cifar100      # ~170 MB
python scripts/prepare_data.py imagenet-r    # ~2.2 GB
python scripts/prepare_data.py imagenet-a    # ImageNet-A-100 (~0.7 GB)
python scripts/prepare_data.py zero-shot     # CLIP only: five zero-shot test sets (~8 GB)
```

**Notes:**
- **Custom paths & existing archives:** To store the datasets elsewhere, pass `--data-dir <folder>` (default: `data`) to both `prepare_data.py` and `ewc_ia3.train`. If you already downloaded ImageNet-R or ImageNet-A, pass `--tar /path/to/archive.tar`. Use `--verify-only` to validate previously extracted ImageNet-R/A folders against the SHA-256 digests in `scripts/prepare_data.py`.
- **Dataset splits:** `splits/imagenet_r.txt` defines the 80/20 split for ImageNet-R (24,000 train / 6,000 test), and `splits/imagenet_a100.txt` defines the 80/20 split over the 100 most frequent classes of ImageNet-A (4,839 train / 1,164 test).
- **CLIP weights:** OpenAI's `clip` package automatically downloads `ViT-B/16` (~350 MB) to `~/.cache/clip` on first run. If your compute nodes are offline, download it beforehand with `python -c "import clip; clip.load('ViT-B/16', device='cpu')"`, or point to a folder that holds it with `--set clip_download_root=<folder>`.

## Running Experiments

### Quick Sanity Check

Check your environment in a few minutes with two short runs (two tasks, one epoch each). CIFAR-100 is the only dataset they need:

```bash
# ViT-B/16
python -m ewc_ia3.train --config configs/table1/cifar100_t10.yaml \
  --set max_tasks=2 epochs=1 --output-dir outputs/check
# CLIP ViT-B/16, without the zero-shot evaluation
python -m ewc_ia3.train --config configs/table2/cifar100.yaml \
  --set max_tasks=2 epochs=1 zero_shot=false --output-dir outputs/check
```

On an A100, the two runs should end with `A_T = 95.75%, F_T = 2.20%` (ViT-B/16) and `A_T = 93.80%, F_T = 2.20%` (CLIP).

### Single Runs and CLI Options

```bash
python -m ewc_ia3.train --config configs/table1/cifar100_t10.yaml --method ewc_ia3 --seed 42
```

- `--config`: One YAML file per task stream, in [configs/table1](configs/table1) (updated Table 1, prototype loss), [configs/table1_linear](configs/table1_linear) (updated Table 1, linear head) or [configs/table2](configs/table2) (CLIP).
- `--method`: `ewc_ia3` (default), `seq_ia3` ($\lambda = 0$), or `joint_ia3` (all classes as a single task, the offline upper bound).
- `--seed`: Random seed (default: `42`).
- `--set key=value`: Override any field in [ewc_ia3/config.py](ewc_ia3/config.py) (e.g., `--set ewc_lambda=30`, or `--set amp=false` for float32).
- `--data-dir`, `--checkpoint`, `--output-dir`: Override the default paths.

Each run writes `log.txt` and `results.json` to `outputs/<config folder>/<config>/<method>/seed<seed>/`, for example `outputs/table1/cifar100_t10/ewc_ia3/seed42/`. The adapter itself is not saved. The path does not depend on `--set`, and a new run overwrites an earlier one at the same path, so give each variant its own `--output-dir`.

### Full Multi-Seed Benchmarks

Use [scripts/run_table.sh](scripts/run_table.sh) to run experiments across seeds (`42`, `43`, `44` by default) and [scripts/summarize.py](scripts/summarize.py) to aggregate the results:

```bash
bash scripts/run_table.sh table1 cifar100_t10 ewc_ia3         # Updated Table 1, prototype loss: all 3 seeds
bash scripts/run_table.sh table1 imagenet_r_t100 seq_ia3 42   # Updated Table 1, prototype loss: single seed
bash scripts/run_table.sh table1_linear imagenet_r_t10 all    # Updated Table 1, linear head: all methods
bash scripts/run_table.sh table2 all all                      # Table 2 (CLIP): all task streams and methods
python scripts/summarize.py                                   # Mean ± std across seeds, next to the reported values
```

- **Run time:** On one A100, a ViT-B/16 run takes from about 10 minutes (ImageNet-A-100, $T=10$) to 1.5 hours (ImageNet-R, $T=100$), and all 45 runs of `table1` (or of `table1_linear`) take about 34 hours. The 27 runs of `table2` take about 7 hours. For a whole table, submit one job per task stream and method; [scripts/slurm_example.sbatch](scripts/slurm_example.sbatch) is a Slurm template.
- **Checking your results:** The last column of `summarize.py` lists our runs with seed 42. On an A100, a run with seed 42 should match them exactly. Keep `num_workers: 4`, because the data-loading workers drive the random augmentation.
- **Options:** `run_table.sh` reads the environment variables `DATA_DIR`, `CHECKPOINT`, `OUTPUT_DIR`, `PYTHON` and `SET`. `SET` holds extra overrides for `--set`, for example `SET="clip_download_root=/path/to/clip"`.

## Using EWC-IA3 in Your Own Training Loop

Copy the `ewc_ia3/` folder into your project. Then add the IA3 gates to a frozen timm ViT, add the EWC penalty to the loss, and consolidate after each task. Each `task` below yields minibatches of inputs and labels:

```python
import torch

from ewc_ia3.ewc import OnlineEWC
from ewc_ia3.ia3 import add_ia3_to_vit, ia3_parameters

modules = add_ia3_to_vit(vit)            # Freeze backbone parameters before adding IA3
ewc = OnlineEWC(modules, strength=30.0)  # strength is lambda

for task in task_stream:
    ewc.start_fisher_estimation()        # Accumulate per-example Fisher during backward passes
    optimizer = torch.optim.Adam(ia3_parameters(modules), lr=5e-4, weight_decay=1e-4)
    for x, y in task:
        loss = criterion(vit, x, y) + ewc.penalty()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    ewc.consolidate()                    # Add the task's Fisher and move the anchor
```

For OpenAI's CLIP ViT models, use `add_ia3_to_clip(model)`. On a GPU, `clip.load` returns `float16` weights: train under `bfloat16` autocast, or call `model.float()` first.

**Integration notes:**
- Train in `bfloat16` or `float32` rather than in `float16` with a `GradScaler`, because gradient scaling multiplies the accumulated Fisher by the square of the loss scale.
- Pass an unscaled, batch-averaged task loss (`reduction="mean"`) to `loss.backward()`.
- Wrap any evaluation or validation forward passes between `start_fisher_estimation()` and `consolidate()` in `torch.no_grad()` so evaluation batches do not accumulate Fisher statistics.

## Repository Structure

```text
ewc_ia3/
  ia3.py          IA3 gates for timm ViT and OpenAI CLIP; single-pass per-example Fisher
  ewc.py          Online EWC penalty, Fisher consolidation, and anchor updates
  vision.py       ViT-B/16 task streams: prototype-loss or linear-head training, nearest-class-mean evaluation
  multimodal.py   CLIP ViT-B/16 task streams with image-text classification
  zero_shot.py    Zero-shot transfer evaluation on five held-out datasets
  data.py         Datasets, image preprocessing, task splits, data loaders, and class names
  metrics.py      Nearest-class-mean classifier, A_T, and F_T computation
  config.py       Dataclass configuration and CLI override parser
  train.py        Main training entry point
configs/
  table1/         ViT-B/16, updated Table 1: prototype loss
  table1_linear/  ViT-B/16, updated Table 1: linear head
  table2/         CLIP ViT-B/16, Table 2
class_names/      Class prompt names for ImageNet-R and ImageNet-A-100
splits/           Deterministic train/test splits for ImageNet-R and ImageNet-A-100
scripts/          Checkpoint download, data preparation, batch runner, summary, Slurm template
```

## Citation

```bibtex
@inproceedings{li2027ewcia3,
  title         = {{EWC-IA3}: Adapter Geometry Determines Forgetting in Continual Parameter-Efficient Fine-Tuning},
  author        = {Li, Xiaoyan and Li, Lanpei and Coppola, Massimo and Lomonaco, Vincenzo and Carta, Antonio},
  booktitle     = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year          = {2027},
  eprint        = {2612.04849},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG}
}
```

## License

Released under the [MIT License](LICENSE). Pretrained weights and datasets are subject to their respective licenses.
