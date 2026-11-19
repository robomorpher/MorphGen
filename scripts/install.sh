#!/usr/bin/env bash
set -euo pipefail

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
exec "${TRAIN_PYTHON:-python3}" -m pip install -r "$root/requirements.txt" "$@"
