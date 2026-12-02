#!/bin/bash
# Example Slurm job. Fill in the placeholders, then submit it from the repository root, for instance:
#   TABLE=table1 STREAM=cifar100_t10 METHOD=ewc_ia3 SEEDS="42 43 44" sbatch scripts/slurm_example.sbatch
# One stream and method with three seeds fits in the 12-hour limit below; the whole of Table 1
# does not (about 37 A100-hours), so submit one job per stream and method.
#SBATCH --job-name=ewc-ia3
#SBATCH --account=<your-account>
#SBATCH --partition=<your-gpu-partition>
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=12:00:00
#SBATCH --output=slurm-%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"

# DataLoader workers create sockets under TMPDIR; a long TMPDIR path can exceed the
# AF_UNIX path limit, so use a short node-local directory.
export TMPDIR="/dev/shm/ewc-ia3-${SLURM_JOB_ID:?}"
mkdir -p "${TMPDIR}"
trap 'rm -rf "${TMPDIR}"' EXIT

# Activate your environment here, e.g.: source <path-to-venv>/bin/activate
bash scripts/run_table.sh "${TABLE:-table1}" "${STREAM:-cifar100_t10}" "${METHOD:-ewc_ia3}" ${SEEDS:-42 43 44}
