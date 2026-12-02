#!/usr/bin/env bash
# Launch from a Linux host with the image and data already staged.
set -euo pipefail
cd "$(dirname "$0")/.."
mode="${1:-full}"
tag="${ANTMAZE_IMAGE:-antmaze-critics:1}"
data_dir="${ANTMAZE_DATA:-$PWD/data}"
run_dir="${ANTMAZE_RUNS:-$PWD/runs}"
case "$mode" in
  smoke) args=(launch --mode smoke --seeds 0); gpu=(--gpus all) ;;
  full) args=(launch); gpu=(--gpus all) ;;
  summary) args=(summary); gpu=() ;;
  *) echo "Usage: bash scripts/h100.sh {smoke|full|summary}" >&2; exit 2 ;;
esac
mkdir -p "$run_dir"
docker run --rm --init --network none "${gpu[@]}" --shm-size=4g \
  -v "$data_dir:/work/data:ro" -v "$run_dir:/work/runs" "$tag" "${args[@]}"
