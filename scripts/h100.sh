#!/usr/bin/env bash
# Launch from a Linux host with the image and data already staged.
set -euo pipefail
cd "$(dirname "$0")/.."
mode="${1:-mini}"
tag="${ANTMAZE_IMAGE:-antmaze-critics:1}"
data_dir="${ANTMAZE_DATA:-$PWD/data}"
run_dir="${ANTMAZE_RUNS:-$PWD/runs}"
mkdir -p "$run_dir"
container=(docker run --rm --init --network none --shm-size=4g
  -v "$data_dir:/work/data:ro" -v "$run_dir:/work/runs")

if [[ "$mode" == mini ]]; then
  devices="${CRL_GPUS:-0,1}"
  if ! [[ "$devices" =~ ^[0-9]+(,[0-9]+)?$ ]]; then
    echo "CRL_GPUS expects one or two GPU ordinals, for example 0 or 0,1" >&2
    exit 2
  fi
  IFS=, read -r first second <<< "$devices"
  train_crl() {
    "${container[@]}" --gpus "device=$1" "$tag" train --condition "$2" --seed 0 --mode full
  }
  if [[ -z "$second" || "$first" == "$second" ]]; then
    train_crl "$first" crl-k2
    train_crl "$first" crl-k5
  else
    "${container[@]}" --gpus "device=$first" "$tag" train --condition crl-k2 --seed 0 --mode full &
    left=$!
    "${container[@]}" --gpus "device=$second" "$tag" train --condition crl-k5 --seed 0 --mode full &
    right=$!
    trap 'kill -TERM "$left" "$right" 2>/dev/null || true; exit 130' INT TERM
    rc=0
    wait "$left" || rc=$?
    wait "$right" || rc=$?
    trap - INT TERM
    if (( rc != 0 )); then exit "$rc"; fi
  fi
  exec python3 scripts/report_crl_pair.py "$run_dir"
fi

case "$mode" in
  smoke) args=(launch --mode smoke --seeds 0); gpu=(--gpus all) ;;
  full) args=(launch); gpu=(--gpus all) ;;
  summary) args=(summary); gpu=() ;;
  *) echo "Usage: bash scripts/h100.sh {mini|smoke|full|summary}" >&2; exit 2 ;;
esac
exec "${container[@]}" "${gpu[@]}" "$tag" "${args[@]}"
