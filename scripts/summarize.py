#!/usr/bin/env python3
"""Average the results of the runs over seeds and compare them with the reported values.

    python scripts/summarize.py [OUTPUT_DIR]     (default: outputs)

Prints, for every stream and method found, the mean A_T and F_T over the available seeds
(and the zero-shot average for CLIP), next to the reported values: the README's updated
Table 1 for table1 and table1_linear, and the paper's Table 2 for table2. With two or more
seeds, the sample standard deviation follows the mean. The last column gives our run with
seed 42, so that a single run with seed 42 can be checked exactly (for example,
bash scripts/run_table.sh table1 cifar100_t10 ewc_ia3 42).

Some reported means average per-seed values rounded to two decimals: all those of the updated
Table 1, and two of Table 2 (the A_T of Joint-IA3 on ImageNet-R and the F_T of Seq-IA3 on
ImageNet-A-100). A three-seed run that reproduces every seed exactly can therefore differ from
them by 0.01.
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

TABLES = ("table1", "table1_linear", "table2")

# Reported means over seeds 42, 43 and 44: (A_T, F_T) for Table 1; (A_T, F_T, zero-shot average) for Table 2.
# table1 and table1_linear: the README's updated Table 1; table2: the paper.
MEANS = {
    ("table1", "cifar100_t10"): {"seq_ia3": (88.38, 10.49), "ewc_ia3": (90.80, 5.10)},
    ("table1", "cifar100_t50"): {"seq_ia3": (88.02, 9.36), "ewc_ia3": (89.63, 6.27)},
    ("table1", "imagenet_r_t10"): {"seq_ia3": (74.29, 13.92), "ewc_ia3": (77.94, 5.38)},
    ("table1", "imagenet_r_t100"): {"seq_ia3": (73.79, 14.68), "ewc_ia3": (77.17, 7.25)},
    ("table1", "imagenet_a_t10"): {"seq_ia3": (67.60, 16.08), "ewc_ia3": (69.78, 7.92)},
    ("table1", "imagenet_a_t50"): {"seq_ia3": (67.11, 19.60), "ewc_ia3": (69.89, 11.12)},
    ("table1_linear", "cifar100_t10"): {"seq_ia3": (87.99, 8.58), "ewc_ia3": (89.37, 5.49)},
    ("table1_linear", "cifar100_t50"): {"seq_ia3": (82.80, 13.90), "ewc_ia3": (87.52, 6.56)},
    ("table1_linear", "imagenet_r_t10"): {"seq_ia3": (75.65, 8.25), "ewc_ia3": (76.05, 6.96)},
    ("table1_linear", "imagenet_r_t100"): {"seq_ia3": (70.18, 16.54), "ewc_ia3": (73.89, 10.23)},
    ("table1_linear", "imagenet_a_t10"): {"seq_ia3": (63.42, 14.52), "ewc_ia3": (65.11, 11.50)},
    ("table1_linear", "imagenet_a_t50"): {"seq_ia3": (57.44, 23.51), "ewc_ia3": (63.57, 12.06)},
    ("table2", "cifar100"): {"seq_ia3": (79.94, 9.70, 68.40), "joint_ia3": (87.39, None, 67.39),
                             "ewc_ia3": (80.15, 8.55, 68.22)},
    ("table2", "imagenet_r"): {"seq_ia3": (81.32, 6.37, 68.36), "joint_ia3": (85.80, None, 69.40),
                               "ewc_ia3": (82.77, 4.17, 69.64)},
    ("table2", "imagenet_a"): {"seq_ia3": (67.74, 8.85, 68.91), "joint_ia3": (73.71, None, 69.22),
                               "ewc_ia3": (67.95, 8.48, 69.01)},
}
# Our runs with seed 42; a run of this code on an A100 GPU should match them exactly. Joint-IA3 of
# the updated Table 1 was run with seed 42 only.
SEED42 = {
    ("table1", "cifar100_t10"): {"seq_ia3": (88.44, 10.41), "joint_ia3": (92.31, None), "ewc_ia3": (90.85, 4.99)},
    ("table1", "cifar100_t50"): {"seq_ia3": (88.18, 9.27), "ewc_ia3": (89.74, 6.18)},
    ("table1", "imagenet_r_t10"): {"seq_ia3": (74.38, 13.96), "joint_ia3": (79.83, None), "ewc_ia3": (77.86, 5.47)},
    ("table1", "imagenet_r_t100"): {"seq_ia3": (73.61, 14.78), "ewc_ia3": (77.14, 7.18)},
    ("table1", "imagenet_a_t10"): {"seq_ia3": (68.03, 16.21), "joint_ia3": (72.16, None), "ewc_ia3": (69.97, 7.62)},
    ("table1", "imagenet_a_t50"): {"seq_ia3": (66.47, 19.71), "ewc_ia3": (69.62, 11.56)},
    ("table1_linear", "cifar100_t10"): {"seq_ia3": (87.98, 8.63), "joint_ia3": (91.30, None),
                                        "ewc_ia3": (89.58, 5.33)},
    ("table1_linear", "cifar100_t50"): {"seq_ia3": (83.25, 13.43), "ewc_ia3": (87.86, 6.26)},
    ("table1_linear", "imagenet_r_t10"): {"seq_ia3": (75.58, 8.36), "joint_ia3": (77.10, None),
                                          "ewc_ia3": (76.11, 6.87)},
    ("table1_linear", "imagenet_r_t100"): {"seq_ia3": (70.50, 16.13), "ewc_ia3": (74.18, 10.10)},
    ("table1_linear", "imagenet_a_t10"): {"seq_ia3": (63.83, 13.92), "joint_ia3": (70.27, None),
                                          "ewc_ia3": (65.69, 11.07)},
    ("table1_linear", "imagenet_a_t50"): {"seq_ia3": (56.12, 25.20), "ewc_ia3": (63.72, 11.97)},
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
                        help="output folder of the runs (default: outputs)")
    root = Path(parser.parse_args().output_dir).expanduser()
    rows = []
    modified = False
    for table in TABLES:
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
                reported = MEANS.get((table, stream_dir.name), {}).get(method)
                seed42 = SEED42.get((table, stream_dir.name), {}).get(method)
                seeds = ",".join(f.parent.name[4:] for f in files)
                if any(differs_from_config(table, stream_dir.name, method, r["config"]) for r in runs):
                    seeds += "*"
                    modified = True
                rows.append((table, stream_dir.name, method, seeds, acc, forgetting, zero_shot, reported, seed42))
    if not rows:
        sys.exit(f"No results under {root}/{{{','.join(TABLES)}}}. scripts/summarize.py reads the runs of "
                 "scripts/run_table.sh and of python -m ewc_ia3.train (pass their output folder if you set one).")
    header = (f"{'table':13} {'stream':16} {'method':10} {'seeds':9} {'A_T':>13} {'F_T':>13} {'ZS':>13}"
              f"   {'reported, mean of 3 seeds':26} our run, seed 42")
    print(header)
    print("-" * len(header))
    for table, stream, method, seeds, acc, forgetting, zero_shot, reported, seed42 in rows:
        ref = " / ".join(fmt(v) for v in reported) if reported else "-"
        ref42 = " / ".join(fmt(v) for v in seed42) if seed42 else "-"
        print(f"{table:13} {stream:16} {method:10} {seeds:9} {stat(acc):>13} {stat(forgetting):>13} "
              f"{stat(zero_shot):>13}   {ref:26} {ref42}")
    if modified:
        print("* includes runs whose settings differ from the config file (e.g., max_tasks or epochs set with "
              "--set, or ViT-B/16 runs made with v1.0.0); they are not comparable with the reported values.")


if __name__ == "__main__":
    main()
