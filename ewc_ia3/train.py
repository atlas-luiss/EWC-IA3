"""Train IA3 on one class-incremental stream and report A_T and F_T.

Examples:
    python -m ewc_ia3.train --config configs/table1/cifar100_t10.yaml
    python -m ewc_ia3.train --config configs/table1/cifar100_t10.yaml --method seq_ia3 --seed 43
    python -m ewc_ia3.train --config configs/table1_linear/imagenet_r_t10.yaml
    python -m ewc_ia3.train --config configs/table2/imagenet_r.yaml --method joint_ia3
    python -m ewc_ia3.train --config configs/table1/cifar100_t10.yaml --set max_tasks=2 epochs=1
"""
from __future__ import annotations

import argparse
import json
import logging
import shlex
import sys
from pathlib import Path

import torch
from torchvision.datasets.folder import IMG_EXTENSIONS

from .config import METHODS, Config, load_config, parse_overrides
from .data import REPO_ROOT

# File lists of the training and test images, one ``<split>/<WordNet ID>/<file>`` per line.
SPLIT_LISTS = {"imagenet_r": "splits/imagenet_r.txt", "imagenet_a": "splits/imagenet_a100.txt"}


def images_in(root: Path) -> set[str]:
    """The images that torchvision's ImageFolder loads from ``root/{train,test}``, named as in the lists."""
    return {f"{split}/{class_dir.name}/{file.name}" for split in ("train", "test")
            for class_dir in (root / split).iterdir() if class_dir.is_dir()
            for file in class_dir.iterdir() if file.suffix.lower() in IMG_EXTENSIONS}


def check_inputs(cfg: Config) -> None:
    """Fail before anything is written if the data of the run are missing, incomplete or split in another
    way, or if the ViT checkpoint is missing."""
    root = cfg.data_root
    data_dir = "" if cfg.data_dir == "data" else f" --data-dir {shlex.quote(cfg.data_dir)}"
    prepare = f"`python scripts/prepare_data.py {cfg.dataset.replace('_', '-')}{data_dir}`"
    if cfg.dataset == "cifar100":  # the MD5 checksums that torchvision checks when it loads the files
        from torchvision.datasets import CIFAR100
        from torchvision.datasets.utils import check_integrity

        files = CIFAR100.train_list + CIFAR100.test_list + [[CIFAR100.meta["filename"], CIFAR100.meta["md5"]]]
        ready = all(check_integrity(str(root / CIFAR100.base_folder / name), md5) for name, md5 in files)
    else:
        ready = (root / "train").is_dir() and (root / "test").is_dir()
    if not ready:
        raise SystemExit(f"{root} is missing or incomplete. Prepare it with {prepare}.")
    if cfg.dataset in SPLIT_LISTS:  # an interrupted preparation, or another train/test split
        split_list = SPLIT_LISTS[cfg.dataset]
        listed = set((REPO_ROOT / split_list).read_text().splitlines())
        found = images_in(root)
        if found != listed:
            raise SystemExit(f"{root} does not match the train/test split in {split_list}: {len(listed - found):,} of "
                             f"its {len(listed):,} images are missing, and {len(found - listed):,} other images are "
                             f"present. Prepare the dataset in another folder with --data-dir, or delete this folder "
                             f"and prepare it again with {prepare}.")
    if cfg.backbone == "vit" and not Path(cfg.checkpoint).is_file():
        raise SystemExit(f"{cfg.checkpoint} not found. Download it with "
                         f"`python scripts/download_checkpoint.py --out {shlex.quote(cfg.checkpoint)}`.")
    if cfg.backbone == "clip" and cfg.zero_shot:
        from .zero_shot import check_zero_shot_data

        try:
            check_zero_shot_data(cfg.zero_shot_root, cfg.zero_shot_datasets)
        except FileNotFoundError as error:
            raise SystemExit(str(error)) from None


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m ewc_ia3.train",
                                     description="Train an IA3 adapter on a class-incremental stream (EWC-IA3, "
                                                 "Seq-IA3 or Joint-IA3) and report the final average accuracy A_T and "
                                                 "average forgetting F_T.")
    parser.add_argument("--config", required=True, help="YAML config, e.g., configs/table1/cifar100_t10.yaml")
    parser.add_argument("--method", choices=METHODS,
                        help="ewc_ia3 (default); seq_ia3, the same without the EWC penalty (lambda = 0); "
                             "joint_ia3, all classes as one task (the offline upper bound)")
    parser.add_argument("--seed", type=int, help="random seed (default: 42)")
    parser.add_argument("--data-dir", help="folder with the prepared datasets (default: data)")
    parser.add_argument("--checkpoint", help="ViT-B/16 ImageNet-21k weights, ViT configs only "
                        "(default: checkpoints/vit_base_patch16_224.augreg_in21k.safetensors)")
    parser.add_argument("--output-dir", help="results go to OUTPUT_DIR/<config folder>/<config>/<method>/seed<seed> "
                                             "(default: outputs)")
    parser.add_argument("--set", nargs="+", action="extend", metavar="KEY=VALUE",
                        help="override config keys (see ewc_ia3/config.py); can be repeated")
    args = parser.parse_args(argv)

    if not Path(args.config).is_file():
        raise SystemExit(f"{args.config} not found; the configs are in configs/table1, configs/table1_linear "
                         "and configs/table2.")
    try:
        overrides = parse_overrides(args.set or [])
    except ValueError as error:
        raise SystemExit(str(error)) from None
    for key in ("method", "seed", "data_dir", "checkpoint", "output_dir"):
        if getattr(args, key) is not None:
            overrides[key] = getattr(args, key)
    try:
        cfg = load_config(args.config, overrides)
    except ValueError as error:  # an unknown key or an invalid value
        raise SystemExit(f"{args.config}{' with --set' if args.set else ''}: {error}") from None
    check_inputs(cfg)

    config = Path(args.config).resolve()
    run_dir = Path(cfg.output_dir).expanduser() / config.parent.name / config.stem / cfg.method / f"seed{cfg.seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "results.json").unlink(missing_ok=True)  # so that an interrupted run leaves no stale results
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(message)s",
        datefmt="%H:%M:%S",
        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(run_dir / "log.txt", mode="w")],
        force=True,
    )
    log = logging.getLogger("ewc_ia3")
    log.info(f"Config: {cfg.to_dict()}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        device_name = f"{torch.cuda.get_device_name(device)}, PyTorch {torch.__version__}, CUDA {torch.version.cuda}"
    else:
        device_name = f"CPU, PyTorch {torch.__version__}"
        log.warning("No GPU found: running on the CPU, which is very slow (the paper used one A100 per run).")
    log.info(f"Device: {device_name}")
    if cfg.backbone == "vit":
        from .vision import run
    else:
        from .multimodal import run
    results = run(cfg, device)

    results = {"config": cfg.to_dict(), "device": device_name, **results}
    if device.type == "cuda":
        results["peak_gpu_memory_gb"] = round(torch.cuda.max_memory_allocated(device) / 2**30, 2)
        log.info(f"Peak GPU memory: {results['peak_gpu_memory_gb']:.2f} GB")
    (run_dir / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    summary = f"A_T = {results['final_avg_accuracy']:.2f}%"
    if cfg.method != "joint_ia3":  # a single task: nothing to forget
        summary += f", F_T = {results['final_avg_forgetting']:.2f}%"
    if "zero_shot_average" in results:
        summary += f", zero-shot average = {results['zero_shot_average']:.2f}%"
    log.info(f"Final: {summary} ({run_dir / 'results.json'})")


if __name__ == "__main__":
    main()
