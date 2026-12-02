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

Official implementation of the paper **EWC-IA3**, accepted at the
[41st AAAI Conference on Artificial Intelligence (AAAI-27)](https://aaai.org/conference/aaai/aaai-27/).

EWC-IA3 adapts a frozen pre-trained Transformer with IA3 (Infused Adapter by Inhibiting and
Amplifying Inner Activations; Liu et al., 2022). IA3 multiplies each channel of six activations in
every block by a learned scale `exp(a_i)`: the outputs of the query, key, value and attention output
projections, the hidden activation of the feed-forward network and its output. Each of these
scalings is an IA3 gate. The log-scales `a_i` are the only trainable parameters and start at zero,
so the adapted model starts as the pre-trained one. The tasks of a class-incremental stream (a
sequence of tasks with disjoint classes, evaluated on all classes seen so far) are learned in
sequence by this single adapter. While learning task `t`, EWC-IA3 minimizes the task loss plus the
online Elastic Weight Consolidation (EWC) penalty

```text
(lambda / 2) * sum_i F_i * (a_i - a*_i)^2,
```

where `lambda` sets the strength of the penalty, `a*` is the adapter at the end of task `t - 1` and
`F` is the sum of the estimates of the diagonal Fisher information of the earlier tasks.

Because `a_i` scales channel `i` multiplicatively, the gradient of a loss with respect to `a_i` is
`sum_p h'_{p,i} * dL/dh'_{p,i}`, where `h'` is the gated activation and `p` runs over the positions
(tokens) that share `a_i`. Each gate evaluates this sum separately for every example of the batch,
from the activation gradients of the ordinary backward pass, so per-example Fisher estimates need no
extra backward pass (see Fisher estimation below).

The memory that EWC-IA3 needs for the adapter and the penalty does not grow with the number of
tasks. Between tasks, the method stores the adapter and the consolidated Fisher, two vectors of the
adapter's size. While a task is learned, it also keeps the anchor `a*` and the running sum of the
task's Fisher. The classifier is not part of this memory: on ViT-B/16, test images are assigned to
the nearest class mean, and the head keeps one mean feature vector per class seen, so it grows with
the number of classes, like the classifier of any class-incremental method.

This repository contains the code for the IA3 results of the paper on a ViT-B/16 Vision Transformer
(Table 1) and on the ViT-B/16 model of CLIP (Contrastive Language-Image Pre-training; Radford et
al., 2021), which pairs an image encoder with a text encoder (Table 2). It covers EWC-IA3, Seq-IA3
(the same adapter trained in sequence without the EWC penalty) and Joint-IA3 (the adapter trained
once on all classes). The baselines and the analyses of Sections 3 and 6 are not part of this
repository: the Fisher structure, the cross-task interference, the batch-gradient Fisher estimator
of Figure 2 (the squared gradient of the batch-mean loss) and the controlled comparison with LoRA
(Low-Rank Adaptation). The `lambda` values are those selected in the paper, on validation data held
out from the first tasks of each stream; this selection is not part of the repository. Figure 2
shows single runs with seed 42. At the selected `lambda`, its points for the per-example estimator
are the seed-42 results that `scripts/summarize.py` prints next to the three-seed means of Table 1.
Other points of the sweep can be run with `--seed 42 --set ewc_lambda=<value>`, with a separate
`--output-dir` for each value (see Outputs).

## Repository structure

```text
ewc_ia3/ia3.py          IA3 gates for timm (PyTorch Image Models) ViTs and CLIP; per-example Fisher
ewc_ia3/ewc.py          Online EWC: penalty, Fisher consolidation and anchor update
ewc_ia3/vision.py       ViT-B/16 streams with a nearest-class-mean head (Table 1)
ewc_ia3/multimodal.py   CLIP ViT-B/16 streams with CLIP's image-text classifier (Table 2)
ewc_ia3/zero_shot.py    Zero-shot transfer datasets and evaluation (Table 2)
ewc_ia3/data.py         Datasets, transforms, class-incremental task streams and class names
ewc_ia3/metrics.py      Nearest-class-mean head, final average accuracy and average forgetting
ewc_ia3/config.py       Run configuration
ewc_ia3/train.py        Experiment entry point
configs/table1/         One configuration per ViT-B/16 stream of Table 1
configs/table2/         One configuration per CLIP stream of Table 2
class_names/            Class names for CLIP's text prompts (ImageNet-R, ImageNet-A-100)
splits/                 Train/test file lists of ImageNet-R and ImageNet-A-100
scripts/                Data and checkpoint preparation, table runner, summary, Slurm example
```

## Installation

The experiments of the paper ran with Python 3.12 and the CUDA 12.8 build of PyTorch 2.8 on one
NVIDIA A100 GPU (64 GB) per run. The package versions are pinned in `requirements.txt` and need
Python 3.11, 3.12 or 3.13 (PyTorch 2.8 has no packages for later versions); installing OpenAI's CLIP
from GitHub requires `git`.

```bash
git clone https://github.com/atlas-luiss/EWC-IA3.git
cd EWC-IA3
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Run all commands from the repository root.

## Running experiments

### Data and checkpoint preparation

```bash
python scripts/download_checkpoint.py        # Table 1 only: ViT-B/16 ImageNet-21k weights, about 400 MB
python scripts/prepare_data.py cifar100      # about 170 MB
python scripts/prepare_data.py imagenet-r    # downloads imagenet-r.tar, about 2.2 GB
python scripts/prepare_data.py imagenet-a    # ImageNet-A-100 (see Splits): downloads imagenet-a.tar, about 0.7 GB
python scripts/prepare_data.py zero-shot     # CLIP only: five zero-shot test sets, downloads about 8 GB
```

If you have already downloaded the official archives of ImageNet-R or ImageNet-A, pass them with
`--tar`, for example `python scripts/prepare_data.py imagenet-r --tar /path/to/imagenet-r.tar`.
`--data-dir` (default `data`) prepares the datasets in another folder; pass the same folder to the
training commands (`--data-dir`, or `DATA_DIR=<folder>` for `scripts/run_table.sh`). The prepared
data take about 20 GB of disk space, because the downloaded archives stay next to the extracted
images. Once the data are prepared, the archives (`data/imagenet-r.tar`, `data/imagenet-a.tar` and
the `.tar.gz` and `.tgz` files that torchvision leaves under `data/cifar100/` and `data/zero_shot/`,
about 10 GB in total) can be deleted. After deleting them, check ImageNet-R and ImageNet-A-100 with
`--verify-only`: without it, the script downloads their archives again. For CIFAR-100 and the
zero-shot sets, running the script again downloads nothing while the extracted files are present.

The scripts create the following files and folders:

```text
checkpoints/vit_base_patch16_224.augreg_in21k.safetensors
data/cifar100/cifar-100-python/
data/imagenet-r/{train,test}/<wnid>/<image>
data/imagenet-a-top100/{train,test}/<wnid>/<image>
data/zero_shot/{food101,pets,flowers102,dtd,stanford_cars}/   # CLIP only
```

Here `<wnid>` is the WordNet ID of a class, the name of its folder in the official archives.

**Checkpoints.** The ViT weights are `vit_base_patch16_224.augreg_in21k` of timm, the ImageNet-21k
ViT-B/16 of the AugReg study (Steiner et al., 2022), downloaded from the Hugging Face Hub (SHA-256
`2d31bb5597c720912f8ea5e4f1de73909a6911798d78ae5d1b9d63a955fed049`, checked by the script). The CLIP
ViT-B/16 weights (about 350 MB) are downloaded by OpenAI's `clip` package on first use, to
`~/.cache/clip`; `--set clip_download_root=<folder>` uses another folder. On clusters whose compute
nodes have no internet access, download them beforehand, for example on a login node:
`python -c "import clip; clip.load('ViT-B/16', device='cpu')"` (add `download_root='<folder>'` if
you set `clip_download_root`).

**Splits.** ImageNet-R (200 classes) and ImageNet-A are distributed without a train/test split,
so the splits used in the paper are given as file lists:

- `splits/imagenet_r.txt`: a random 80/20 split of ImageNet-R, 24,000 training and 6,000 test
  images;
- `splits/imagenet_a100.txt`: ImageNet-A-100, the 100 ImageNet-A classes with the most images
  (ties broken by descending WordNet ID); 20% of the images of each class, rounded down, are
  test images, which gives 4,839 training and 1,164 test images.

The files in `class_names/` hold the class names used in CLIP's text prompts in the paper (for
ImageNet-A-100, the WordNet synonym lists); other names change the results.

`prepare_data.py` extracts exactly these files from the official archives
(`https://people.eecs.berkeley.edu/~hendrycks/imagenet-r.tar` and `.../imagenet-a.tar`). It checks
the SHA-256 of each list and a SHA-256 digest of all extracted images, so the data match those
of the paper. `python scripts/prepare_data.py imagenet-r --verify-only` checks an existing folder.
CIFAR-100 is downloaded with torchvision, which checks the MD5 checksums of the files.

**Zero-shot datasets.** Table 2 measures zero-shot transfer on the test splits of Food-101,
Oxford-IIIT Pets, Flowers-102, DTD (Describable Textures Dataset, torchvision's partition 1) and
Stanford Cars. The first four are downloaded with torchvision, which checks their MD5 checksums. The
original Stanford Cars links are offline, so the script takes its test split from a copy on the
Hugging Face Hub (`tanganke/stanford_cars`, pinned to the revision used for the paper): two Parquet
files, checked by their SHA-256.

**Task order.** Classes are numbered in the order of their folder names (WordNet IDs), or by the
CIFAR-100 label, and consecutive groups of classes form the tasks. The class order is the same
for every seed; the seed sets the order of the training data and the augmentation.

### Quick check

A two-task run with one epoch per task checks the setup in a few minutes on a GPU. It needs only the
ViT checkpoint and CIFAR-100 (the first two commands above); the CLIP weights are downloaded on
first use. The commands below write their results to `outputs/cifar100_t10/ewc_ia3/seed42/` and
`outputs/cifar100/ewc_ia3/seed42/`:

```bash
python -m ewc_ia3.train --config configs/table1/cifar100_t10.yaml --set max_tasks=2 epochs=1
python -m ewc_ia3.train --config configs/table2/cifar100.yaml --set max_tasks=2 epochs=1 zero_shot=false
```

The second command checks a CLIP run without the zero-shot evaluation. A CLIP run with
`zero_shot: true` (the default) checks, before training, that the zero-shot test sets are
prepared and complete.

### Command-line options

`--method` selects the row of the table: `ewc_ia3` (default), `seq_ia3` (the same training without
the EWC penalty) or `joint_ia3` (one task with all classes, the upper reference). Any config key can
be overridden with `--set key=value`, for example `--set ewc_lambda=30` for the strength `lambda` of
the penalty (the keys and their defaults are listed in `ewc_ia3/config.py`); `--seed`, `--data-dir`,
`--checkpoint` and `--output-dir` are also available as flags. Training uses bfloat16 mixed
precision (`amp: true`), which needs an NVIDIA Ampere or newer GPU to be fast; `--set amp=false`
trains in float32 (CLIP then needs about twice the GPU memory) but does not reproduce the paper's
runs exactly.

### Reproducing Tables 1 and 2

```bash
bash scripts/run_table.sh table1 cifar100_t10 ewc_ia3        # seeds 42, 43 and 44
bash scripts/run_table.sh table1 imagenet_r_t100 seq_ia3 42  # a single seed
bash scripts/run_table.sh table2 all all                     # every CLIP stream and method
python scripts/summarize.py                                  # means over seeds, next to the paper's values
```

`run_table.sh` reads the environment variables `DATA_DIR`, `CHECKPOINT`, `OUTPUT_DIR` and
`PYTHON`, and `SET` for extra config overrides: space-separated `key=value` pairs whose values
contain no spaces (for example `SET="clip_download_root=<folder>"`).
If you set `OUTPUT_DIR`, pass the same folder to `scripts/summarize.py`.

`scripts/slurm_example.sbatch` runs the same script as a Slurm job.

Joint-IA3 trains once on all classes, so `run_table.sh` runs it in Table 1 only with the 10-task
config of each dataset; the paper repeats that value for the longer streams.

The tables give the settings of each config and the results reported in the paper, in %: the final
average accuracy A_T and the average forgetting F_T, as the mean over seeds 42, 43 and 44 (± the
standard deviation for EWC-IA3). `lambda` is the EWC strength, and Time is the wall-clock duration
of one EWC-IA3 run, evaluation included, on one NVIDIA A100 GPU (64 GB) with 8 CPU cores and 32 GB
of host memory. All runs of the two tables (three seeds) take about 37 A100-hours for Table 1 and
about 7 A100-hours for Table 2. The peak GPU memory allocated by PyTorch in a run is about 16 GB on
ViT-B/16 and 19 GB on CLIP.

**Table 1** (ViT-B/16, nearest-class-mean head)

| Config (`configs/table1/`) | Stream | Batch | `lambda` | Seq-IA3 A_T / F_T | Joint-IA3 A_T | EWC-IA3 A_T (↑) | EWC-IA3 F_T (↓) | Time |
|---|---|---|---|---|---|---|---|---|
| `cifar100_t10` | CIFAR-100, 10 tasks | 128 | 100 | 84.40 / 14.92 | 92.14 | 89.17 ± 0.22 | 5.14 ± 0.10 | 55 min |
| `cifar100_t50` | CIFAR-100, 50 tasks | 128 | 100 | 76.65 / 21.09 | | 85.93 ± 0.21 | 8.47 ± 0.19 | 1 h 18 min |
| `imagenet_r_t10` | ImageNet-R, 10 tasks | 128 | 30 | 69.09 / 19.64 | 78.50 | 75.61 ± 0.11 | 5.44 ± 0.19 | 43 min |
| `imagenet_r_t100` | ImageNet-R, 100 tasks | 128 | 30 | 65.21 / 22.82 | | 72.02 ± 0.06 | 11.78 ± 0.09 | 1 h 54 min |
| `imagenet_a_t10` | ImageNet-A-100, 10 tasks | 24 | 10 | 58.84 / 28.43 | 72.19 | 67.83 ± 0.59 | 13.01 ± 1.12 | 13 min |
| `imagenet_a_t50` | ImageNet-A-100, 50 tasks | 24 | 30 | 57.79 / 27.34 | | 62.62 ± 0.64 | 17.35 ± 0.51 | 22 min |

All Table 1 configs train for 40 epochs per task with Adam (learning rate 5e-4, weight decay 1e-4).

**Table 2** (CLIP ViT-B/16, 10 tasks; ZS is the mean zero-shot accuracy on the five datasets)

| Config (`configs/table2/`) | Stream | `lambda` | Seq-IA3 A_T / F_T / ZS | Joint-IA3 A_T / ZS | EWC-IA3 A_T (↑) | EWC-IA3 F_T (↓) | EWC-IA3 ZS (↑) | Time |
|---|---|---|---|---|---|---|---|---|
| `cifar100` | CIFAR-100 | 10 | 79.94 / 9.70 / 68.40 | 87.39 / 67.39 | 80.15 ± 0.29 | 8.55 ± 0.41 | 68.22 ± 0.17 | 21 min |
| `imagenet_r` | ImageNet-R | 30 | 81.32 / 6.37 / 68.36 | 85.80 / 69.40 | 82.77 ± 0.14 | 4.17 ± 0.10 | 69.64 ± 0.09 | 12 min |
| `imagenet_a` | ImageNet-A-100 | 3 | 67.74 / 8.85 / 68.91 | 73.71 / 69.22 | 67.95 ± 0.27 | 8.48 ± 0.09 | 69.01 ± 0.15 | 10 min |

All Table 2 configs train for 10 epochs per task with batch size 128 and Adam (learning rate
5e-4, weight decay 1e-4).

Let a_{t,i} be the accuracy on the test images of task i after training on task t, predicting
among all classes seen so far. A_T is the mean of a_{T,i} over all T tasks, and F_T is the mean,
over i < T, of (max_{t < T} a_{t,i}) - a_{T,i}, where a negative difference counts as zero.

`scripts/summarize.py` computes each mean and standard deviation from the unrounded results of
the runs, while the paper computed them from results rounded to two decimals, so the last digit
can differ by 0.01.

**Reproducibility.** In our checks on NVIDIA A100 GPUs, repeated runs with the same seed gave
identical results, and the released code reproduces the runs of the paper exactly (checked for seed
42 of every stream and method). `scripts/summarize.py` also prints the results of the paper's runs
with seed 42, so a single run can be checked against them. It reads the folders written by
`scripts/run_table.sh`: run a single seed with
`bash scripts/run_table.sh table1 cifar100_t10 ewc_ia3 42`, or pass `--output-dir outputs/table1`
(`outputs/table2` for CLIP) to `python -m ewc_ia3.train`. No deterministic-algorithm flags are set,
so other GPUs or software versions can change the results slightly. Keep `num_workers: 4`, because
the data-loader workers seed the random augmentation.

### Outputs

`python -m ewc_ia3.train` writes to `outputs/<config>/<method>/seed<seed>/`, and
`scripts/run_table.sh` to `outputs/<table>/<config>/<method>/seed<seed>/`; `--output-dir` (or
`OUTPUT_DIR` for the script) changes the root. Each run writes two files. `log.txt` holds the loss
of every epoch and A_t and F_t after every task. `results.json` holds the configuration of the run
(`config`), the `device`, A_T and F_T in % (`final_avg_accuracy`, `final_avg_forgetting`), the
accuracy matrix a_{t,i} as fractions between 0 and 1 (`accuracy_matrix`), the peak GPU memory
(`peak_gpu_memory_gb`) and, for CLIP, the zero-shot accuracies in % (`zero_shot_accuracy`,
`zero_shot_average`). A run replaces the files of an earlier run with the same config, method and
seed, also when its `--set` overrides differ, so give such runs their own `--output-dir` (or
`OUTPUT_DIR`).

### Training details

**ViT-B/16 (Table 1).** The backbone is frozen, and IA3 gates are applied in every block to the
query, key and value outputs, the output of the attention projection, the hidden activation of the
feed-forward network (after its GELU) and the output of the feed-forward network: 82,944 parameters.
Each task is learned with a prototype loss. Within a mini-batch, the prototype of a class is the
mean of the normalized features of its images; for an image's own class, the image itself is left
out, unless it is the only image of that class. Each image is scored against the prototypes of all
classes of the task by cosine similarity divided by a temperature of 0.07 (a class absent from the
batch scores 0), and the cross-entropy over these scores is minimized. Mini-batches with a single
class are skipped. Test images are classified with a cosine nearest-class-mean head: the mean
feature of each class is computed from its training images, without augmentation, right after its
task is learned, and is kept fixed afterwards. Training images are augmented with a random resized
crop to 224 pixels (scale 0.7 to 1.0), a random horizontal flip and color jitter (brightness,
contrast and saturation 0.4, hue 0.1); test images, and the training images from which the class
means are computed, are resized to 256 and center-cropped to 224. All images are normalized with the
ImageNet mean and standard deviation.

**CLIP ViT-B/16 (Table 2).** The same IA3 gates are applied to every block of both the image and the
text encoder: 138,240 parameters. Each task is learned with the cross-entropy over CLIP's image-text
similarities to the prompts "a good photo of a {class}." of its classes. A test image is assigned to
the seen class whose prompt is most similar. Training images use CLIP's own preprocessing plus a
random horizontal flip. After the last task, zero-shot transfer is measured with the prompts "a
photo of a {class}." The log-scales are kept within [-6, 6] after every step, as a safeguard.

**Fisher estimation.** At every training step of a task, each gate computes a score per example and
log-scale: the part of the gradient of the batch loss that flows through the example's own
activations, multiplied by the batch size. This score equals the gradient of the example's own loss
when that loss depends only on the example's activations, as for CLIP's image encoder; with the
in-batch prototypes of the ViT loss, the other images of the batch also contribute to it. The gate
squares these scores, and at the end of the task their average over all examples and steps is added
to the consolidated Fisher `F`, and the anchor `a*` moves to the current adapter. For CLIP's text
encoder, the examples are the class prompts of the task: the score of a prompt is the part of the
gradient of the batch loss that flows through that prompt, multiplied by the number of prompts, so
all images of the batch contribute to it. Joint-IA3 has a single task and no Fisher estimation;
Seq-IA3 estimates the Fisher but does not use it (`lambda = 0`).

## Using EWC-IA3 in your own training loop

```python
import torch

from ewc_ia3.ewc import OnlineEWC
from ewc_ia3.ia3 import add_ia3_to_vit, ia3_parameters

modules = add_ia3_to_vit(vit)        # a timm ViT; freeze its own parameters first
ewc = OnlineEWC(modules, strength=30.0)

for task in stream:
    ewc.start_fisher_estimation()    # each IA3 gate now accumulates its per-example Fisher
    optimizer = torch.optim.Adam(ia3_parameters(modules), lr=5e-4, weight_decay=1e-4)
    for x, y in task:
        loss = criterion(vit, x, y) + ewc.penalty()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    ewc.consolidate()                # add this task's Fisher to F and move the anchor
```

Run your script from the repository root, or add the root to `PYTHONPATH`, so that `ewc_ia3` can be
imported. `add_ia3_to_clip(model)` does the same for OpenAI's ViT-based CLIP models. The per-example
scores assume a task loss averaged over the batch (the default reduction of
`torch.nn.functional.cross_entropy`) and not scaled before `backward()`. With float16 mixed
precision and `torch.amp.GradScaler`, the gates would record the scaled gradients, and the Fisher
would grow by the square of the loss scale, so train in bfloat16, as this repository does, or in
float32. Every forward pass with gradients enabled counts its examples, so run any evaluation under
`torch.no_grad()` between `start_fisher_estimation()` and `consolidate()`.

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

The code is released under the MIT License (see `LICENSE`). The pre-trained weights and the
datasets are downloaded from their original sources and are subject to their own terms.
