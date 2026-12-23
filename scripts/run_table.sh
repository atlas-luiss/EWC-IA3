#!/usr/bin/env bash
# Reproduce the IA3 rows of the README's updated Table 1 (ViT-B/16) or of Table 2 (CLIP).
#
#   scripts/run_table.sh TABLE STREAM METHOD [SEED ...]
#
# TABLE   table1         updated Table 1, prototype loss
#         table1_linear  updated Table 1, linear head
#         table2         Table 2 (CLIP)
# STREAM  the task stream: a config name in configs/TABLE (e.g., cifar100_t10, imagenet_r),
#         or "all"
# METHOD  ewc_ia3, seq_ia3, joint_ia3, or "all"
# SEED    default: 42 43 44 (the reported values are their mean)
#
# Joint-IA3 trains once on all classes, so in Table 1 it is run only with the 10-task
# config of each dataset. Results go to
# $OUTPUT_DIR/TABLE/STREAM/METHOD/seedN/{log.txt,results.json}; summarize them with
# scripts/summarize.py.
#
# Environment: PYTHON (default python), DATA_DIR (default data),
# CHECKPOINT (default checkpoints/vit_base_patch16_224.augreg_in21k.safetensors),
# OUTPUT_DIR (default outputs), and SET, extra config overrides passed to --set
# (e.g., SET="clip_download_root=/path/to/clip"). Relative paths are taken from the
# repository root, because the script runs from there.
set -euo pipefail
cd "$(dirname "$0")/.."

usage="usage: $0 {table1|table1_linear|table2} {STREAM|all} {ewc_ia3|seq_ia3|joint_ia3|all} [SEED ...]"
[[ $# -ge 3 ]] || { echo "$usage" >&2; exit 1; }
table=$1 stream=$2 method=$3
shift 3
seeds=("$@")
[[ ${#seeds[@]} -eq 0 ]] && seeds=(42 43 44)
case $table in
  table1|table1_linear|table2) ;;
  *) echo "unknown table: $table (choose table1, table1_linear or table2)" >&2; exit 1 ;;
esac

if [[ $stream == all ]]; then
  streams=()
  for f in configs/"$table"/*.yaml; do streams+=("$(basename "$f" .yaml)"); done
else
  if [[ ! -f configs/$table/$stream.yaml ]]; then
    names=$(basename -s .yaml configs/"$table"/*.yaml | tr '\n' ' ')
    echo "unknown stream: $stream; choose all or one of: ${names% }" >&2
    exit 1
  fi
  streams=("$stream")
fi
case $method in
  all) methods=(ewc_ia3 seq_ia3 joint_ia3) ;;
  ewc_ia3|seq_ia3|joint_ia3) methods=("$method") ;;
  *) echo "unknown method: $method; choose ewc_ia3, seq_ia3, joint_ia3 or all" >&2; exit 1 ;;
esac

for s in "${streams[@]}"; do
  for m in "${methods[@]}"; do
    # One joint run per dataset: skip the long-stream configs of Table 1.
    if [[ $m == joint_ia3 && $table == table1* && $s != *_t10 ]]; then
      echo "Skipping joint_ia3 for $s: Joint-IA3 is run once per dataset, with its 10-task config."
      continue
    fi
    for seed in "${seeds[@]}"; do
      "${PYTHON:-python}" -m ewc_ia3.train --config "configs/$table/$s.yaml" --method "$m" --seed "$seed" \
        --data-dir "${DATA_DIR:-data}" \
        --checkpoint "${CHECKPOINT:-checkpoints/vit_base_patch16_224.augreg_in21k.safetensors}" \
        --output-dir "${OUTPUT_DIR:-outputs}" ${SET:+--set $SET}
    done
  done
done
