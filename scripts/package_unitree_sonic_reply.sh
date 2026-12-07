#!/usr/bin/env bash
# Sync GR00T-WholeBodyControl + unitree_g1_replay into a portable delivery tree.
# Default destination: ../unitree_sonic_reply (sibling of this repo).
set -euo pipefail

SRC_REPLAY="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SRC_SONIC="${SRC_SONIC:-$SRC_REPLAY/../GR00T-WholeBodyControl}"
DST="${DST:-$SRC_REPLAY/../unitree_sonic_reply}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --sonic-root) SRC_SONIC="$2"; shift 2 ;;
    --dst) DST="$2"; shift 2 ;;
    -h|--help)
      echo "Usage: $0 [--sonic-root PATH] [--dst PATH]"
      exit 0
      ;;
    *) echo "Unknown arg: $1" >&2; exit 1 ;;
  esac
done

SRC_SONIC="$(cd "$SRC_SONIC" && pwd)"
mkdir -p "$DST"
DST="$(cd "$DST" && pwd)"

echo "[package] sonic : $SRC_SONIC"
echo "[package] replay: $SRC_REPLAY"
echo "[package] dst   : $DST"

RSYNC_EXCLUDES=(
  --exclude '.git/'
  --exclude '.venv/'
  --exclude '__pycache__/'
  --exclude '*.pyc'
  --exclude '.mypy_cache/'
  --exclude '.pytest_cache/'
  --exclude '.ruff_cache/'
  --exclude '.cache/'
  --exclude '*.trt'
  --exclude 'gear_sonic_deploy/build/'
  --exclude 'gear_sonic_deploy/target/'
  --exclude '**/CMakeFiles/'
  --exclude '**/CMakeCache.txt'
  --exclude '885_to_sonic_convert copy.py'
)

# --copy-links: materialize HF ONNX symlinks into real files for offline hosts.
rsync -a --delete --copy-links \
  "${RSYNC_EXCLUDES[@]}" \
  "$SRC_SONIC/" "$DST/GR00T-WholeBodyControl/"

rsync -a --delete --copy-links \
  "${RSYNC_EXCLUDES[@]}" \
  --exclude 'scripts/package_unitree_sonic_reply.sh' \
  "$SRC_REPLAY/" "$DST/unitree_g1_replay/"

# Drop absolute host paths from sample camera_source; replay can pass --camera-data.
CAM_JSON="$DST/unitree_g1_replay/data/sonic_demo/episode_0000_lerobot_v3/meta/camera_source.json"
if [[ -f "$CAM_JSON" ]]; then
  python3 - <<PY
import json
from pathlib import Path
p = Path("$CAM_JSON")
data = json.loads(p.read_text())
data["dataset_dir"] = ""
data["note"] = (
    "Fill dataset_dir after downloading the Unitree HF dataset, "
    "or pass --camera-data to replay.py"
)
p.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
print("[package] cleared absolute dataset_dir in", p)
PY
fi

# Ensure sibling layout marker used by setup/deploy defaults.
ln -sfn GR00T-WholeBodyControl "$DST/SONIC"
ln -sfn unitree_g1_replay "$DST/replay"

echo "[package] done. Next: write/refresh $DST/README.md and scripts/setup_env.sh"
echo "[package] sizes:"
du -sh "$DST/GR00T-WholeBodyControl" "$DST/unitree_g1_replay" "$DST" 2>/dev/null || true
