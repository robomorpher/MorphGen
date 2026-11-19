#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'USAGE'
Usage: bash scripts/generate.sh COUNT MIN_JOINTS MAX_JOINTS PROCESSES PROJECT [--only_urdf]

Generate COUNT robot arms with MIN_JOINTS to MAX_JOINTS arm joints (2-8).
Use PROCESSES CPU workers and write to embodiments/PROJECT.
  --only_urdf   Skip cuRobo files. Still write the raw URDF, RoboTwin config and index.
  -h, --help    Show this help and exit.

Example: bash scripts/generate.sh 1 6 6 1 demo
USAGE
}

positional=()
flags=()
for arg in "$@"; do
  case "$arg" in
    -h|--help) usage; exit 0 ;;
    --only_urdf) flags=(--only_urdf) ;;
    *) positional+=("$arg") ;;
  esac
done
set -- "${positional[@]}"

if [[ $# -ne 5 || -z $5 ]]; then
  usage >&2
  exit 2
fi

data_num=${1:-100}
min_joints=${2:-6}
max_joints=${3:-7}
processes=${4:-10}
project_name=$5

TIMEFORMAT='Time taken: %3R s'
time python utils/generate_random_urdfs.py \
  --data_num "$data_num" \
  --min_joints "$min_joints" \
  --max_joints "$max_joints" \
  --processes "$processes" \
  --project_name "$project_name" \
  "${flags[@]}"
