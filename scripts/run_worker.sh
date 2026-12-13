#!/usr/bin/env bash
set -euo pipefail

stage=${1:?Usage: bash scripts/run_worker.sh STAGING_FOLDER RUN_ID CODE_COMMIT}
run=${2:?Missing run ID}
commit=${3:?Missing Git commit}
if [[ ! "$run" =~ ^[[:alnum:]][[:alnum:]_.-]{0,79}$ ]] || [[ ! "$commit" =~ ^[a-f0-9]{40}$ ]]; then
    printf '%s\n' 'Invalid run ID or Git commit' >&2
    exit 2
fi

source_dir=$(cd -- "$(dirname -- "$0")/.." && pwd)
cd "$source_dir"
scratch="/workspace/tf_flowers_msml603/$run"
mkdir -p "$scratch" "$stage/results"
export FLOWERS_CODE_COMMIT="$commit"
export PYTHONPATH="$scratch/deps:$source_dir"
export OPENBLAS_NUM_THREADS=4
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export PYTHONUNBUFFERED=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=""
printf 'Run %s\n' "$run"

python -m pip --disable-pip-version-check install --no-index --no-deps \
    --find-links "$stage/inputs/wheels" --target "$scratch/deps" \
    'scikit-image==0.25.2' 'imageio==2.37.0' 'tifffile==2025.5.10'
if [[ -f "$stage/inputs/SHA256SUMS" ]]; then
    (cd "$stage/inputs" && sha256sum --check SHA256SUMS)
fi
python -m flowers extract --archive "$stage/inputs/flower_photos.tgz" --destination "$scratch"
python -m flowers prepare --archive "$stage/inputs/flower_photos.tgz" --data-root "$scratch/flower_photos" \
    --results "$stage/results" --run-id "$run"
python -m flowers classic --data-root "$scratch/flower_photos" --jobs 4 \
    --results "$stage/results" --run-id "$run"

gpu_uuid=$(nvidia-smi -i 0 --query-gpu=uuid --format=csv,noheader)
if [[ ! "$gpu_uuid" =~ ^GPU-[[:xdigit:]-]+$ ]]; then
    printf '%s\n' 'Could not resolve the UUID of physical GPU index 0' >&2
    exit 2
fi
nvidia-smi -i 0 --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv
export CUDA_VISIBLE_DEVICES="$gpu_uuid"
python -m flowers resnet --data-root "$scratch/flower_photos" --weights "$stage/inputs/resnet18-f37072fd.pth" \
    --device cuda --jobs 4 --results "$stage/results" --run-id "$run"
python -m flowers package --results "$stage/results" --run-id "$run"
