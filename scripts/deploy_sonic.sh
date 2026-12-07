#!/usr/bin/env bash
# Start SONIC C++ deploy (zmq_manager) from unitree_g1_replay.
# Default SONIC checkout: sibling ../GR00T-WholeBodyControl
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SONIC_ROOT="${SONIC_ROOT:-$ROOT/../GR00T-WholeBodyControl}"
DEPLOY_TARGET="real"
LOW_LATENCY=false

USAGE="Usage: $0 [deploy] [sim|real|IFACE] [--sonic-root PATH] [--low-latency]
  From unitree_g1_replay:
    bash scripts/deploy_sonic.sh
    bash scripts/deploy_sonic.sh deploy enp5s0
    bash scripts/deploy_sonic.sh deploy --low-latency"

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  echo "$USAGE"
  exit 0
fi

# Optional leading "deploy" for README symmetry with Psi0 script.
if [[ "${1:-}" == "deploy" ]]; then
  shift
fi

if [[ -n "${1:-}" && "$1" != --* ]]; then
  DEPLOY_TARGET="$1"
  shift
fi

while [[ $# -gt 0 ]]; do
  case "$1" in
    --sonic-root)
      SONIC_ROOT="$2"
      shift 2
      ;;
    --low-latency)
      LOW_LATENCY=true
      shift
      ;;
    -h|--help)
      echo "$USAGE"
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      echo "$USAGE" >&2
      exit 1
      ;;
  esac
done

SONIC_ROOT="$(cd "$SONIC_ROOT" && pwd)"
DEPLOY_DIR="$SONIC_ROOT/gear_sonic_deploy"
if [[ ! -d "$DEPLOY_DIR" ]]; then
  echo "[deploy] missing $DEPLOY_DIR (pass --sonic-root)" >&2
  exit 1
fi

# Prefer the same HF hub cache used by 885_to_sonic_convert.py.
find_hf_release_snapshot() {
  local hub="${HF_HUB_CACHE:-${HF_HOME:-$HOME/.cache/huggingface}/hub}"
  local snaps="$hub/models--nvidia--GEAR-SONIC/snapshots"
  [[ -d "$snaps" ]] || return 1
  local snap
  # Newest first; require encoder+decoder (+ planner when present).
  while IFS= read -r snap; do
    if [[ -f "$snap/model_encoder.onnx" && -f "$snap/model_decoder.onnx" ]]; then
      printf '%s\n' "$snap"
      return 0
    fi
  done < <(find "$snaps" -mindepth 1 -maxdepth 1 -type d -printf '%T@ %p\n' 2>/dev/null | sort -nr | awk '{print $2}')
  return 1
}

link_if_missing() {
  local dest="$1" src="$2"
  if [[ -e "$dest" ]]; then
    return 0
  fi
  if [[ ! -e "$src" ]]; then
    return 1
  fi
  mkdir -p "$(dirname "$dest")"
  ln -sfn "$src" "$dest"
  echo "[deploy] linked $dest -> $src"
}

ensure_release_models() {
  local release="$DEPLOY_DIR/policy/release"
  local planner_dir="$DEPLOY_DIR/planner/target_vel/V2"
  mkdir -p "$release" "$planner_dir"

  local need_link=false
  for f in model_encoder.onnx model_decoder.onnx; do
    [[ -f "$release/$f" ]] || need_link=true
  done
  [[ -f "$planner_dir/planner_sonic.onnx" ]] || need_link=true

  if [[ "$need_link" == true ]]; then
    local snap=""
    if snap="$(find_hf_release_snapshot)"; then
      echo "[deploy] filling missing ONNX from HF cache: $snap"
      link_if_missing "$release/model_encoder.onnx" "$snap/model_encoder.onnx" || true
      link_if_missing "$release/model_decoder.onnx" "$snap/model_decoder.onnx" || true
      if [[ -f "$snap/observation_config.yaml" ]]; then
        link_if_missing "$release/observation_config.yaml" "$snap/observation_config.yaml" || true
      fi
      link_if_missing "$planner_dir/planner_sonic.onnx" "$snap/planner_sonic.onnx" || true
    fi
  fi

  local missing=()
  for f in \
    "$release/model_encoder.onnx" \
    "$release/model_decoder.onnx" \
    "$planner_dir/planner_sonic.onnx"; do
    [[ -f "$f" ]] || missing+=("$f")
  done
  if ((${#missing[@]})); then
    echo "[deploy] missing required ONNX model(s):" >&2
    printf '  %s\n' "${missing[@]}" >&2
    echo "[deploy] download into $DEPLOY_DIR, e.g.:" >&2
    echo "  hf download nvidia/GEAR-SONIC \\" >&2
    echo "    model_encoder.onnx model_decoder.onnx observation_config.yaml planner_sonic.onnx \\" >&2
    echo "    --local-dir /tmp/gear-sonic && \\" >&2
    echo "    mkdir -p $release $planner_dir && \\" >&2
    echo "    ln -sfn /tmp/gear-sonic/model_encoder.onnx $release/model_encoder.onnx && \\" >&2
    echo "    ln -sfn /tmp/gear-sonic/model_decoder.onnx $release/model_decoder.onnx && \\" >&2
    echo "    ln -sfn /tmp/gear-sonic/planner_sonic.onnx $planner_dir/planner_sonic.onnx" >&2
    exit 1
  fi
}

ensure_release_models

cd "$DEPLOY_DIR"
# setup_env.sh / ROS setup expand optional env vars; disable nounset while sourcing.
# shellcheck disable=SC1091
set +u
source scripts/setup_env.sh
set -u

# Conda base can inject an older libstdc++ that breaks ROS Humble.
if [[ -n "${LD_LIBRARY_PATH:-}" ]]; then
  LD_LIBRARY_PATH="$(printf '%s' "$LD_LIBRARY_PATH" | tr ':' '\n' | grep -v anaconda | paste -sd: - || true)"
  export LD_LIBRARY_PATH
fi
if [[ -f /usr/lib/x86_64-linux-gnu/libstdc++.so.6 ]]; then
  export LD_LIBRARY_PATH="/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  unset LD_PRELOAD
  export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6
fi

DEPLOY_ARGS=(--input-type zmq_manager)
if [[ "$LOW_LATENCY" == true ]]; then
  LOW_LATENCY_MODEL="policy/low_latency/model"
  LOW_LATENCY_CONFIG="policy/low_latency/observation_config.yaml"
  for REQUIRED_FILE in \
    "${LOW_LATENCY_MODEL}_decoder.onnx" \
    "${LOW_LATENCY_MODEL}_encoder.onnx" \
    "$LOW_LATENCY_CONFIG"; do
    if [[ ! -f "$REQUIRED_FILE" ]]; then
      echo "[deploy] Missing low-latency file: $PWD/$REQUIRED_FILE" >&2
      exit 1
    fi
  done
  DEPLOY_ARGS+=(--cp "$LOW_LATENCY_MODEL" --obs-config "$LOW_LATENCY_CONFIG")
  echo "[deploy] SONIC model=low-latency (SMPL 4-frame lookahead)"
else
  echo "[deploy] SONIC model=release (default)"
fi

echo "[deploy] sonic-root=$SONIC_ROOT target=$DEPLOY_TARGET input=zmq_manager"
./deploy.sh "${DEPLOY_ARGS[@]}" "$DEPLOY_TARGET"
