#!/usr/bin/env bash
# Create unitree_g1_replay/.venv with replay + Brainco/Dex1 DDS deps.
# Delivery layout: this repo + sibling SONIC (GR00T-WholeBodyControl).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SONIC_ROOT="${SONIC_ROOT:-$ROOT/../GR00T-WholeBodyControl}"
PYTHON_BIN="${PYTHON_BIN:-python3.10}"
VENV="$ROOT/.venv"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --sonic-root)
      SONIC_ROOT="$2"
      shift 2
      ;;
    --python)
      PYTHON_BIN="$2"
      shift 2
      ;;
    -h|--help)
      echo "Usage: $0 [--sonic-root PATH] [--python python3.10]"
      exit 0
      ;;
    *)
      echo "Unknown arg: $1" >&2
      exit 1
      ;;
  esac
done

SONIC_ROOT="$(cd "$SONIC_ROOT" && pwd)"
UNITREE_SDK="$SONIC_ROOT/external_dependencies/unitree_sdk2_python"

if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
  echo "[setup] missing $PYTHON_BIN; install Python 3.10+ or pass --python" >&2
  exit 1
fi
if [[ ! -d "$SONIC_ROOT" ]]; then
  echo "[setup] SONIC root not found: $SONIC_ROOT" >&2
  echo "  Pass --sonic-root /path/to/GR00T-WholeBodyControl" >&2
  exit 1
fi
if [[ ! -f "$UNITREE_SDK/setup.py" ]]; then
  echo "[setup] unitree_sdk2_python missing under $UNITREE_SDK" >&2
  exit 1
fi

echo "[setup] venv: $VENV"
echo "[setup] sonic: $SONIC_ROOT"
"$PYTHON_BIN" -m venv "$VENV"
# shellcheck disable=SC1091
source "$VENV/bin/activate"
python -m pip install -U pip setuptools wheel
python -m pip install -r "$ROOT/requirements.txt"
# Install Unitree DDS SDK into this venv (pulls cyclonedds==0.10.2).
python -m pip install -e "$UNITREE_SDK"

python - <<'PY'
import cyclonedds  # noqa: F401
import unitree_sdk2py  # noqa: F401
print("[setup] OK: cyclonedds + unitree_sdk2py importable in .venv")
PY

cat <<EOF
[setup] Done. Activate before replay:

  source $VENV/bin/activate

Brainco/Dex1 also need SONIC on PYTHONPATH for the eef package
(replay_real_sonic.py adds --sonic-root automatically).
EOF
