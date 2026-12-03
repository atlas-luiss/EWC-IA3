#!/usr/bin/env python3
"""Average the results of scripts/run_table.sh over seeds and compare them with the paper.

    python scripts/summarize.py [OUTPUT_DIR]     (default: outputs)

Prints, for every stream and method found, the mean A_T and F_T over the available seeds
(and the zero-shot average for CLIP), next to the values reported in the paper. With two or
more seeds, the sample standard deviation follows the mean, as in the paper. The last column
gives the paper's run with seed 42, so that a single run with seed 42 can be checked exactly
(for example, bash scripts/run_table.sh table1 cifar100_t10 ewc_ia3 42).

A three-seed run that reproduces each seed exactly prints 85.79 for the A_T of Joint-IA3 on
ImageNet-R in Table 2, where the paper gives 85.80, and 8.86 for the F_T of Seq-IA3 on
ImageNet-A-100, where the paper gives 8.85: for these two values, the paper averaged per-seed
values rounded to two decimals.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ewc_ia3.config import load_config  # noqa: E402

# Paper values: (A_T, F_T) for Table 1; (A_T, F_T, zero-shot average) for Table 2; means of seeds 42-44.
PAPER = {
    ("table1", "cifar100_t10"): {"seq_ia3": (84.40, 14.92), "joint_ia3": (92.14, None), "ewc_ia3": (89.17, 5.14)},
    ("table1", "cifar100_t50"): {"seq_ia3": (76.65, 21.09), "ewc_ia3": (85.93, 8.47)},
    ("table1", "imagenet_r_t10"): {"seq_ia3": (69.09, 19.64), "joint_ia3": (78.50, None), "ewc_ia3": (75.61, 5.44)},
    ("table1", "imagenet_r_t100"): {"seq_ia3": (65.21, 22.82), "ewc_ia3": (72.02, 11.78)},
    ("table1", "imagenet_a_t10"): {"seq_ia3": (58.84, 28.43), "joint_ia3": (72.19, None), "ewc_ia3": (67.83, 13.01)},
    ("table1", "imagenet_a_t50"): {"seq_ia3": (57.79, 27.34), "ewc_ia3": (62.62, 17.35)},
    ("table2", "cifar100"): {"seq_ia3": (79.94, 9.70, 68.40), "joint_ia3": (87.39, None, 67.39),
                             "ewc_ia3": (80.15, 8.55, 68.22)},
    ("table2", "imagenet_r"): {"seq_ia3": (81.32, 6.37, 68.36), "joint_ia3": (85.80, None, 69.40),
                               "ewc_ia3": (82.77, 4.17, 69.64)},
    ("table2", "imagenet_a"): {"seq_ia3": (67.74, 8.85, 68.91), "joint_ia3": (73.71, None, 69.22),
                               "ewc_ia3": (67.95, 8.48, 69.01)},
}
# The paper's runs with seed 42 (the released code reproduces them exactly on A100 GPUs).
SEED42 = {
    ("table1", "cifar100_t10"): {"seq_ia3": (84.25, 15.06), "joint_ia3": (92.28, None), "ewc_ia3": (89.09, 5.23)},
    ("table1", "cifar100_t50"): {"seq_ia3": (76.11, 21.69), "ewc_ia3": (85.72, 8.66)},
    ("table1", "imagenet_r_t10"): {"seq_ia3": (69.11, 19.66), "joint_ia3": (78.27, None), "ewc_ia3": (75.71, 5.26)},
    ("table1", "imagenet_r_t100"): {"seq_ia3": (65.45, 22.39), "ewc_ia3": (72.08, 11.67)},
    ("table1", "imagenet_a_t10"): {"seq_ia3": (60.11, 26.77), "joint_ia3": (72.16, None), "ewc_ia3": (68.30, 12.48)},
    ("table1", "imagenet_a_t50"): {"seq_ia3": (58.49, 26.18), "ewc_ia3": (62.60, 17.34)},
    ("table2", "cifar100"): {"seq_ia3": (80.15, 9.49, 68.56), "joint_ia3": (87.60, None, 67.34),
                             "ewc_ia3": (80.48, 8.08, 68.18)},
    ("table2", "imagenet_r"): {"seq_ia3": (81.34, 6.45, 68.26), "joint_ia3": (85.75, None, 69.38),
                               "ewc_ia3": (82.92, 4.05, 69.57)},
    ("table2", "imagenet_a"): {"seq_ia3": (67.90, 8.64, 69.04), "joint_ia3": (73.63, None, 69.29),
                               "ewc_ia3": (68.25, 8.41, 69.16)},
}
METHOD_ORDER = ("seq_ia3", "joint_ia3", "ewc_ia3")


def fmt(value) -> str:
    return "-" if value is None else f"{value:.2f}"


def stat(values: list[float] | None) -> str:
    if values is None:
        return "-"
    return f"{mean(values):.2f} ± {stdev(values):.2f}" if len(values) > 1 else f"{values[0]:.2f}"


# Keys not compared with the config file: the seed and method (shown in their own columns), paths, and
# whether the zero-shot evaluation runs (which does not change A_T or F_T).
IGNORED_KEYS = {"seed", "method", "data_dir", "output_dir", "checkpoint", "clip_download_root", "zero_shot"}


def differs_from_config(table: str, stream: str, method: str, config: dict) -> bool:
    """True if a run used other settings than its config file (e.g., a quick check with --set)."""
    path = ROOT / "configs" / table / f"{stream}.yaml"
    if not path.exists():
        return True
    reference = load_config(path, {"method": method}).to_dict()
    return any(config.get(key) != value for key, value in reference.items() if key not in IGNORED_KEYS)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output_dir", nargs="?", default="outputs",
                        help="root folder of the runs of scripts/run_table.sh (default: outputs)")
    root = Path(parser.parse_args().output_dir).expanduser()
    rows = []
    modified = False
    for table in ("table1", "table2"):
        for stream_dir in sorted((root / table).glob("*")):
            for method in METHOD_ORDER:
                files = sorted((stream_dir / method).glob("seed*/results.json"))
                if not files:
                    continue
                runs = [json.loads(f.read_text()) for f in files]
                acc = [r["final_avg_accuracy"] for r in runs]
                forgetting = None if method == "joint_ia3" else [r["final_avg_forgetting"] for r in runs]
                with_zero_shot = all("zero_shot_average" in r for r in runs)
                zero_shot = [r["zero_shot_average"] for r in runs] if with_zero_shot else None
                paper = PAPER.get((table, stream_dir.name), {}).get(method)
                seed42 = SEED42.get((table, stream_dir.name), {}).get(method)
                seeds = ",".join(f.parent.name[4:] for f in files)
                if any(differs_from_config(table, stream_dir.name, method, r["config"]) for r in runs):
                    seeds += "*"
                    modified = True
                rows.append((table, stream_dir.name, method, seeds, acc, forgetting, zero_shot, paper, seed42))
    if not rows:
        sys.exit(f"No results under {root}/table1 or {root}/table2. scripts/summarize.py reads the runs of "
                 "scripts/run_table.sh (pass its OUTPUT_DIR if you set one), and a run of python -m ewc_ia3.train "
                 f"when its --output-dir is {root}/table1 or {root}/table2.")
    header = (f"{'table':7} {'stream':16} {'method':10} {'seeds':9} {'A_T':>13} {'F_T':>13} {'ZS':>13}"
              f"   {'paper, mean of 3 seeds':24} paper, seed 42")
    print(header)
    print("-" * len(header))
    for table, stream, method, seeds, acc, forgetting, zero_shot, paper, seed42 in rows:
        ref = " / ".join(fmt(v) for v in paper) if paper else "-"
        ref42 = " / ".join(fmt(v) for v in seed42) if seed42 else "-"
        print(f"{table:7} {stream:16} {method:10} {seeds:9} {stat(acc):>13} {stat(forgetting):>13} "
              f"{stat(zero_shot):>13}   {ref:24} {ref42}")
    if modified:
        print("* includes runs whose settings differ from the config file (e.g., max_tasks or epochs set with "
              "--set); they are not comparable with the paper.")


if __name__ == "__main__":
    main()
