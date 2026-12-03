<h1 align="center">
  EWC-IA3: Adapter Geometry Determines Forgetting in Continual Parameter-Efficient Fine-Tuning
</h1>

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

Official PyTorch implementation of **EWC-IA3**, accepted at the
[41st AAAI Conference on Artificial Intelligence (AAAI-27)](https://aaai.org/conference/aaai/aaai-27/).

## Overview

Continual parameter-efficient fine-tuning (PEFT) often mitigates forgetting by expanding prompts, routing modules, or subspace adapters across tasks. **EWC-IA$^3$** shows that adapter parameterization itself plays a primary role: pretrained Transformer representations exhibit a diagonal-dominant activation-space Fisher, which IA$^3$'s coordinate-wise scaling preserves. Building on this geometry, EWC-IA$^3$ adapts a frozen ViT-B/16 or CLIP ViT-B/16 backbone using a single shared IA$^3$ adapter regularized with online diagonal Elastic Weight Consolidation (EWC).

**Key properties:**
- **Constant $O(P)$ adapter memory:** Maintains one shared IA$^3$ adapter and one consolidated diagonal Fisher vector, with no replay buffer or task-specific modules.
- **Exact per-example Fisher in one backward pass:** Exploits IA$^3$'s multiplicative scaling to accumulate per-example Fisher scores directly from activation gradients during the standard backward pass, avoiding minibatch gradient cancellation.
- **Supports vision and vision-language continual learning:** Covers ViT-B/16 (with a nearest-class-mean head) and CLIP ViT-B/16 (with continual learning and zero-shot transfer evaluation), including `Seq-IA3` ($\lambda = 0$) and `Joint-IA3` (offline joint upper bound).

## Main Results

Results are averaged over three seeds (`42`, `43`, `44`), reporting final average accuracy $A_T$ ($\uparrow$, in %), average forgetting $F_T$ ($\downarrow$, in %), and mean zero-shot accuracy $\mathrm{ZS}$ ($\uparrow$, in %) across five held-out datasets.

### ViT-B/16 (ImageNet-21k, Nearest-Class-Mean Head)

| Config (`configs/table1/`) | Task Sequence | $\lambda$ | Seq-IA3 ($A_T$ / $F_T$) | Joint-IA3 ($A_T$) | EWC-IA3 ($A_T$ $\uparrow$) | EWC-IA3 ($F_T$ $\downarrow$) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `cifar100_t10` | CIFAR-100, 10 tasks | 100 | 84.40 / 14.92 | 92.14 | 89.17 ± 0.22 | 5.14 ± 0.10 |
| `cifar100_t50` | CIFAR-100, 50 tasks | 100 | 76.65 / 21.09 | — | 85.93 ± 0.21 | 8.47 ± 0.19 |
| `imagenet_r_t10` | ImageNet-R, 10 tasks | 30 | 69.09 / 19.64 | 78.50 | 75.61 ± 0.11 | 5.44 ± 0.19 |
| `imagenet_r_t100` | ImageNet-R, 100 tasks | 30 | 65.21 / 22.82 | — | 72.02 ± 0.06 | 11.78 ± 0.09 |
| `imagenet_a_t10` | ImageNet-A-100, 10 tasks | 10 | 58.84 / 28.43 | 72.19 | 67.83 ± 0.59 | 13.01 ± 1.12 |
| `imagenet_a_t50` | ImageNet-A-100, 50 tasks | 30 | 57.79 / 27.34 | — | 62.62 ± 0.64 | 17.35 ± 0.51 |

*All ViT-B/16 configs train for 40 epochs per task using Adam ($\mathrm{lr} = 5\times 10^{-4}$, weight decay $10^{-4}$) with batch size 128 (24 for ImageNet-A-100).*

### CLIP ViT-B/16 (10 Tasks)

| Config (`configs/table2/`) | Task Sequence | $\lambda$ | Seq-IA3 ($A_T$ / $F_T$ / $\mathrm{ZS}$) | Joint-IA3 ($A_T$ / $\mathrm{ZS}$) | EWC-IA3 ($A_T$ $\uparrow$) | EWC-IA3 ($F_T$ $\downarrow$) | EWC-IA3 ($\mathrm{ZS}$ $\uparrow$) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `cifar100` | CIFAR-100 | 10 | 79.94 / 9.70 / 68.40 | 87.39 / 67.39 | 80.15 ± 0.29 | 8.55 ± 0.41 | 68.22 ± 0.17 |
| `imagenet_r` | ImageNet-R | 30 | 81.32 / 6.37 / 68.36 | 85.80 / 69.40 | 82.77 ± 0.14 | 4.17 ± 0.10 | 69.64 ± 0.09 |
| `imagenet_a` | ImageNet-A-100 | 3 | 67.74 / 8.85 / 68.91 | 73.71 / 69.22 | 67.95 ± 0.27 | 8.48 ± 0.09 | 69.01 ± 0.15 |

*All CLIP configs train for 10 epochs per task using Adam ($\mathrm{lr} = 5\times 10^{-4}$, weight decay $10^{-4}$) with batch size 128. Zero-shot transfer is evaluated on Food-101, Oxford-IIIT Pets, Flowers-102, DTD, and Stanford Cars.*

## Installation

Tested with Python 3.12 and PyTorch 2.8.0 (CUDA 12.8) on a single NVIDIA A100 (64 GB) GPU. Pinned dependencies in [requirements.txt](requirements.txt) support Python 3.11–3.13 (`git` is required to install OpenAI CLIP):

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
- **Custom paths & existing archives:** Pass `--data-dir <folder>` (default: `data`) to store datasets elsewhere, or `--tar /path/to/archive.tar` if you already downloaded ImageNet-R or ImageNet-A. Use `--verify-only` to validate previously extracted ImageNet-R/A folders against the exact SHA-256 digests in `splits/`.
- **Dataset splits:** `splits/imagenet_r.txt` defines the 80/20 split for ImageNet-R (24,000 train / 6,000 test), and `splits/imagenet_a100.txt` defines the 80/20 split over the 100 most frequent classes of ImageNet-A (4,839 train / 1,164 test).
- **CLIP weights:** OpenAI's `clip` package automatically downloads `ViT-B/16` (~350 MB) to `~/.cache/clip` on first run. On offline compute nodes, pre-download via `python -c "import clip; clip.load('ViT-B/16', device='cpu')"` or pass `--set clip_download_root=<folder>`.

## Running Experiments

### Quick Sanity Check

Verify your environment in a few minutes with a 2-task, 1-epoch run:

```bash
python -m ewc_ia3.train --config configs/table1/cifar100_t10.yaml --set max_tasks=2 epochs=1
python -m ewc_ia3.train --config configs/table2/cifar100.yaml --set max_tasks=2 epochs=1 zero_shot=false
```

### Single Runs and CLI Options

```bash
python -m ewc_ia3.train --config configs/table1/cifar100_t10.yaml --method ewc_ia3 --seed 42
```

- `--method`: `ewc_ia3` (default), `seq_ia3` ($\lambda = 0$), or `joint_ia3` (single-task offline upper bound).
- `--set key=value`: Override any field in [ewc_ia3/config.py](ewc_ia3/config.py) (e.g., `--set ewc_lambda=30` or `--set amp=false` for float32).
- `--data-dir`, `--checkpoint`, `--output-dir`: Override default paths. Runs write `log.txt` and `results.json` to `outputs/<config>/<method>/seed<seed>/` (existing runs at the same path are overwritten).

### Full Multi-Seed Benchmarks

Use [scripts/run_table.sh](scripts/run_table.sh) to run experiments across seeds (`42`, `43`, `44` by default) and [scripts/summarize.py](scripts/summarize.py) to aggregate results:

```bash
bash scripts/run_table.sh table1 cifar100_t10 ewc_ia3        # All 3 seeds on ViT-B/16 CIFAR-100 (10 tasks)
bash scripts/run_table.sh table1 imagenet_r_t100 seq_ia3 42  # Single seed
bash scripts/run_table.sh table2 all all                     # All CLIP task sequences and methods
python scripts/summarize.py                                  # Print mean ± std across seeds
```

`run_table.sh` accepts `DATA_DIR`, `CHECKPOINT`, `OUTPUT_DIR`, `PYTHON`, and `SET` environment variables (e.g., `SET="clip_download_root=/path/to/clip"`). See [scripts/slurm_example.sbatch](scripts/slurm_example.sbatch) for Slurm job submission. Keep `num_workers: 4` when reproducing exact augmentation order.

## Using EWC-IA3 in Your Own Training Loop

```python
import torch

from ewc_ia3.ewc import OnlineEWC
from ewc_ia3.ia3 import add_ia3_to_vit, ia3_parameters

modules = add_ia3_to_vit(vit)        # Freeze backbone parameters before adding IA3
ewc = OnlineEWC(modules, strength=30.0)

for task in task_sequence:
    ewc.start_fisher_estimation()    # Accumulate per-example Fisher during backward passes
    optimizer = torch.optim.Adam(ia3_parameters(modules), lr=5e-4, weight_decay=1e-4)
    for x, y in task:
        loss = criterion(vit, x, y) + ewc.penalty()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    ewc.consolidate()                # Consolidate current task Fisher and update anchor
```

For CLIP models, use `add_ia3_to_clip(model)`.

**Integration notes:**
- Use `bfloat16` or `float32` rather than `float16` with `GradScaler`, because gradient scaling distorts the accumulated Fisher scores by the square of the loss scale.
- Pass an unscaled, batch-averaged task loss (`reduction="mean"`) to `loss.backward()`.
- Wrap any evaluation or validation forward passes between `start_fisher_estimation()` and `consolidate()` in `torch.no_grad()` so evaluation batches do not accumulate Fisher statistics.

## Repository Structure

```text
ewc_ia3/
  ia3.py          IA3 gates for timm ViT and OpenAI CLIP; single-pass per-example Fisher
  ewc.py          Online EWC penalty, Fisher consolidation, and anchor updates
  vision.py       ViT-B/16 task sequences with nearest-class-mean evaluation
  multimodal.py   CLIP ViT-B/16 task sequences with image-text classification
  zero_shot.py    Zero-shot transfer evaluation on five held-out datasets
  data.py         Dataset loaders, transforms, task sequence splits, and class names
  metrics.py      Nearest-class-mean classifier, A_T, and F_T computation
  config.py       Dataclass configuration and CLI override parser
  train.py        Main training entry point
configs/
  table1/         ViT-B/16 configurations
  table2/         CLIP ViT-B/16 configurations
class_names/      Class prompt names for ImageNet-R and ImageNet-A-100
splits/           Deterministic train/test splits for ImageNet-R and ImageNet-A-100
scripts/          Checkpoint download, data preparation, batch runner, summary, Slurm template
```

## Citation

```bibtex
@inproceedings{li2027ewcia3,
  title     = {{EWC-IA3}: Adapter Geometry Determines Forgetting in Continual Parameter-Efficient Fine-Tuning},
  author    = {Li, Xiaoyan and Li, Lanpei and Coppola, Massimo and Lomonaco, Vincenzo and Carta, Antonio},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## License

Released under the [MIT License](LICENSE). Pretrained weights and datasets are subject to their respective licenses.
