#!/usr/bin/env bash
# Stop SONIC C++ deploy and restore G1 onboard motion control (MotionSwitcher "ai").
# Usage: bash scripts/stop_sonic_deploy.sh [DDS_IFACE]
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DDS_IFACE="${1:-enp7s0}"
SONIC_ROOT="${SONIC_ROOT:-$ROOT/../GR00T-WholeBodyControl}"
SONIC_ROOT="$(cd "$SONIC_ROOT" && pwd)"
PYTHON="$ROOT/.venv/bin/python"
[[ -x "$PYTHON" ]] || PYTHON="$(command -v python3)"

echo "[stop] sonic-root=$SONIC_ROOT dds=${DDS_IFACE}"

# Best-effort ZMQ stop.
"$PYTHON" - "$SONIC_ROOT" <<'PY' || true
import sys, time
from pathlib import Path
sys.path.insert(0, sys.argv[1])
try:
    import zmq
    from gear_sonic.utils.teleop.zmq import zmq_planner_sender as packer
except Exception as exc:
    print(f"[stop] skip ZMQ ({exc})")
    raise SystemExit(0)
ctx = zmq.Context()
sock = ctx.socket(zmq.PUB)
sock.linger = 200
try:
    sock.connect("tcp://127.0.0.1:5556")
    time.sleep(0.2)
    for _ in range(10):
        sock.send(packer.build_command_message(start=False, stop=True, planner=False))
        time.sleep(0.05)
    print("[stop] sent ZMQ stop")
finally:
    sock.close(0)
    ctx.term()
PY

pkill -f "replay_real_sonic.py" 2>/dev/null || true
pkill -TERM -f "./target/release/g1_deploy_onnx_ref" 2>/dev/null || true
sleep 2
pkill -KILL -f "./target/release/g1_deploy_onnx_ref" 2>/dev/null || true
pkill -TERM -f "just run g1_deploy_onnx_ref" 2>/dev/null || true
pkill -TERM -f "bash scripts/deploy_sonic.sh" 2>/dev/null || true
pkill -TERM -f "/bin/bash ./deploy.sh --input-type zmq_manager" 2>/dev/null || true
sleep 1
pgrep -af "g1_deploy_onnx_ref|deploy_sonic|replay_real_sonic" || echo "[stop] deploy processes cleared"

"$PYTHON" - "$DDS_IFACE" <<'PY'
import sys, time
from unitree_sdk2py.core.channel import ChannelFactoryInitialize
from unitree_sdk2py.comm.motion_switcher.motion_switcher_client import MotionSwitcherClient

iface = sys.argv[1]
ChannelFactoryInitialize(0, iface)
msc = MotionSwitcherClient()
msc.SetTimeout(5.0)
msc.Init()
code, info = msc.CheckMode()
print(f"[stop] CheckMode before: code={code} info={info}")
for mode in ("ai", "normal", "sport"):
    code, _ = msc.SelectMode(mode)
    print(f"[stop] SelectMode({mode!r}) -> {code}")
    time.sleep(0.5)
    c2, info2 = msc.CheckMode()
    print(f"[stop] CheckMode after {mode}: code={c2} info={info2}")
    if c2 == 0 and info2 and info2.get("name"):
        print(f"[stop] restored onboard mode: {info2.get('name')}")
        break
else:
    print("[stop] WARNING: use Unitree remote to re-enter AI/sport if needed")
PY
