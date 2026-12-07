#!/usr/bin/env python3
"""Replay 885 motion tokens on SONIC C++ deploy over ZMQ Protocol v4.

Preferred input is a **LeRobot v3.0** dataset (``--data-dir``) from
``885_to_sonic_convert.py``. Body tokens go out on ZMQ pose v4; hands use DDS
with Brainco raw 6D×2 (``teleop.*_hand_joints``, no Psi0 2D→6D broadcast) or
Dex1 1D+1D.
"""

from __future__ import annotations

import argparse
import importlib.util
import math
import signal
import sys
import threading
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

SONIC_ROOT = _REPO_ROOT.parent / "GR00T-WholeBodyControl"
TOKEN_HZ = 50.0
CONFIRMATION = "REPLAY_SONIC"
TOPICS = {b"command", b"planner", b"pose"}
HAND_ZERO = np.zeros((1, 7), dtype=np.float32)
HAND_OPEN_12 = np.zeros(12, dtype=np.float64)
SUPPORTED_EEF = ("none", "brainco", "dex1")


class Shutdown:
    requested = False

    def wait(self, seconds: float) -> bool:
        deadline = time.monotonic() + seconds
        while not self.requested:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return False
            time.sleep(min(remaining, 0.02))
        return True


def ensure_eef_import_path(sonic_root: Path) -> None:
    """Require local ``unitree_g1_replay/.venv`` + sibling SONIC for hand DDS.

    Delivery layout is this repo + SONIC (GR00T-WholeBodyControl). Do not borrow
    Psi0 / teleop site-packages. Create the venv once with::

        bash scripts/setup_venv.sh --sonic-root /path/to/GR00T-WholeBodyControl
        source .venv/bin/activate
    """
    root = sonic_root.resolve()
    if str(root) not in sys.path:
        # ``eef.brainco`` / ``eef.dex1`` live in the SONIC checkout.
        sys.path.insert(0, str(root))

    try:
        import cyclonedds  # noqa: F401
        import unitree_sdk2py  # noqa: F401
    except ImportError as exc:
        venv = Path(__file__).resolve().parent / ".venv"
        raise ImportError(
            "Brainco/Dex1 need cyclonedds + unitree_sdk2py inside "
            "unitree_g1_replay/.venv (do not use Psi0/teleop envs).\n"
            "  cd unitree_g1_replay\n"
            f"  bash scripts/setup_venv.sh --sonic-root {root}\n"
            f"  source {venv}/bin/activate\n"
            f"Original error: {exc}"
        ) from exc

    eef_marker = root / "eef" / "brainco" / "brainco.py"
    if not eef_marker.is_file():
        raise ImportError(
            f"SONIC eef package not found under {root}. "
            "Pass --sonic-root to the GR00T-WholeBodyControl checkout delivered with this repo."
        )


def _quantize_tokens(tokens: np.ndarray) -> np.ndarray:
    # Match Psi0's FSQ grid. Official encoder outputs are already on this grid.
    return np.round(np.clip(tokens, -0.625, 0.625).astype(np.float32) * 16) / 16


def _load_885_convert_module():
    """Import ``885_to_sonic_convert.py`` (module name starts with a digit)."""
    path = _REPO_ROOT / "885_to_sonic_convert.py"
    spec = importlib.util.spec_from_file_location("convert_885_to_sonic", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_rollout(path: Path, episode_idx: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    """Load tokens from a LeRobot v3 dataset directory."""
    path = Path(path).expanduser().resolve()
    from utils.lerobot_v3_sonic import is_lerobot_v3_dataset, load_lerobot_v3_episode

    if not is_lerobot_v3_dataset(path):
        raise FileNotFoundError(f"{path}: expected a LeRobot v3 dataset directory (meta/info.json)")
    tokens, time_s, hand_cmd, eef = load_lerobot_v3_episode(path, episode_idx=episode_idx)
    if (
        tokens.ndim != 2 or tokens.shape[1] != 64 or len(tokens) == 0
        or not np.isfinite(tokens).all()
        or hand_cmd.shape != (len(tokens), 12) or not np.isfinite(hand_cmd).all()
        or time_s.shape != (len(tokens),) or not np.isfinite(time_s).all()
    ):
        raise ValueError(f"{path}: invalid LeRobot v3 episode {episode_idx}")
    return _quantize_tokens(tokens), time_s.astype(np.float64), hand_cmd, eef


def generate_rollout(args: argparse.Namespace, directory: Path) -> Path:
    convert_mod = _load_885_convert_module()
    episode = args.episode
    output = Path(args.cache_dir or directory) / f"{episode.stem}_lerobot_v3"
    fields = convert_mod.convert_with_tokens(episode, args.sonic_root, args.model_dir, args.source_hz)
    convert_mod.save_lerobot_v3(output, [fields])
    print(f"[SONIC] Saved LeRobot v3 dataset {output}", flush=True)
    return output

def load_packer(sonic_root: Path):
    path = sonic_root / "gear_sonic/utils/teleop/zmq/zmq_planner_sender.py"
    spec = importlib.util.spec_from_file_location("sonic_zmq_packer", path)
    if spec is None or spec.loader is None:
        raise ValueError(f"cannot load SONIC ZMQ packer from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _warn_dds_network(dds_interface: str) -> None:
    """Warn about dual-homed robot subnets / missing NIC before Brainco init."""
    try:
        import subprocess

        link = subprocess.check_output(
            ["ip", "-br", "link", "show", dds_interface], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        print(
            f"[SONIC] WARNING: DDS NIC {dds_interface!r} not found. "
            "Brainco will likely hang. Use --dds-interface <robot-eth>.",
            flush=True,
        )
        return
    if "UP" not in link:
        print(f"[SONIC] WARNING: DDS NIC {dds_interface} is not UP ({link})", flush=True)

    try:
        addr_out = subprocess.check_output(["ip", "-4", "-br", "addr"], text=True)
    except OSError:
        return
    iface_cidrs: dict[str, list[str]] = {}
    for line in addr_out.splitlines():
        parts = line.split()
        if len(parts) < 3:
            continue
        name, cidrs = parts[0], parts[2:]
        iface_cidrs[name] = [c for c in cidrs if "/" in c]
    mine = iface_cidrs.get(dds_interface, [])
    if not mine:
        print(
            f"[SONIC] WARNING: {dds_interface} has no IPv4 address; DDS discovery will fail.",
            flush=True,
        )
        return
    # Same /24 on eth+wifi is a common CycloneDDS multicast failure mode.
    def net24(cidr: str) -> str | None:
        ip = cidr.split("/", 1)[0].split(".")
        return ".".join(ip[:3]) if len(ip) == 4 else None

    my_nets = {net24(c) for c in mine if net24(c)}
    conflicts = []
    for name, cidrs in iface_cidrs.items():
        if name == dds_interface or name in ("lo",):
            continue
        for c in cidrs:
            n = net24(c)
            if n and n in my_nets:
                conflicts.append(f"{name}({c})")
    if conflicts:
        print(
            f"[SONIC] WARNING: {dds_interface} shares 192.168.x.0/24 with {', '.join(conflicts)}. "
            "DDS multicast may go to the wrong NIC (often WiFi). Prefer: "
            f"sudo ip link set wlp6s0 down   # or remove robot subnet from WiFi",
            flush=True,
        )


def probe_brainco_dds(dds_interface: str, timeout_s: float = 3.0) -> dict[str, int]:
    """Count Brainco state samples on ``dds_interface`` in a subprocess.

    ``ChannelFactory`` is a process-wide singleton; probing in-process would pin
    the DDS domain before ``Brainco`` constructs its publishers/subscribers.
    """
    import subprocess

    iface = dds_interface or ""
    script = r"""
import sys, time
from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber
from unitree_sdk2py.idl.unitree_go.msg.dds_ import MotorStates_
iface = sys.argv[1] or None
timeout = float(sys.argv[2])
ChannelFactoryInitialize(0, iface)
topics = ("rt/brainco/left/state", "rt/brainco/right/state")
subs = []
for topic in topics:
    sub = ChannelSubscriber(topic, MotorStates_)
    sub.Init()
    subs.append((topic, sub))
counts = {topic: 0 for topic in topics}
deadline = time.monotonic() + timeout
while time.monotonic() < deadline:
    for topic, sub in subs:
        if sub.Read(0.05) is not None:
            counts[topic] += 1
    if all(counts.values()):
        break
print(counts["rt/brainco/left/state"], counts["rt/brainco/right/state"])
"""
    result = subprocess.run(
        [sys.executable, "-c", script, iface, str(timeout_s)],
        check=False,
        capture_output=True,
        text=True,
        timeout=timeout_s + 5.0,
    )
    if result.returncode != 0:
        err = (result.stderr or result.stdout or "probe failed").strip()
        raise RuntimeError(err.splitlines()[-1] if err else "Brainco DDS probe failed")
    left_s, right_s = (result.stdout or "0 0").strip().split()[-2:]
    return {
        "rt/brainco/left/state": int(left_s),
        "rt/brainco/right/state": int(right_s),
    }


def create_brainco_hand(dds_interface: str):
    """Active Brainco DDS driver (same path as Psi0 ``replay_real.py`` / pico teleop).

    Uses ``Brainco.set_hand_targets`` so dataset hand joints stay raw L6+R6 — no
    ``set_2d_targets`` / 2D→6D broadcast.
    """
    from eef.brainco.brainco import Brainco

    iface = dds_interface or "enp7s0"
    _warn_dds_network(iface)
    print(
        f"[SONIC] Probing Brainco DDS on {iface} (rt/brainco/{{left,right}}/state)...",
        flush=True,
    )
    counts = probe_brainco_dds(iface, timeout_s=3.0)
    print(
        f"[SONIC] DDS probe: left_state={counts['rt/brainco/left/state']} "
        f"right_state={counts['rt/brainco/right/state']} samples",
        flush=True,
    )
    if not any(counts.values()):
        raise TimeoutError(
            f"No Brainco state on {iface}. Robot-local hand service is not enough — "
            "host must receive rt/brainco/*/state. Check eth NIC, disable WiFi on the "
            "same subnet, and confirm brainco_hand_service is publishing."
        )

    print(
        f"[SONIC] Initializing Brainco "
        f"(dds_interface={iface})...",
        flush=True,
    )
    hand = Brainco(passive=False, network_interface=iface)
    hand.change_open_pose(801)
    hand.set_hand_targets(HAND_OPEN_12.copy())
    print(
        "[SONIC] Brainco ready — replaying hand_cmd as raw 12D (L6+R6) via DDS",
        flush=True,
    )
    return hand


def shutdown_brainco_hand(hand) -> None:
    if hand is None:
        return
    try:
        hand.set_hand_targets(HAND_OPEN_12.copy())
        time.sleep(0.1)
    except Exception as exc:
        print(f"[SONIC] Brainco open-on-exit failed: {exc}", flush=True)
    try:
        hand.close()
    except Exception as exc:
        print(f"[SONIC] Brainco close failed: {exc}", flush=True)
    print("[SONIC] Brainco shutdown complete", flush=True)


def create_dex1_hand(dds_interface: str):
    """Active Dex1 DDS driver (same path as Psi0 ``replay_real.py``)."""
    from eef.dex1.dex1 import Dex1

    print(
        f"[SONIC] Initializing Dex1 (dds_interface={dds_interface or 'default'})...",
        flush=True,
    )
    hand = Dex1(network_interface=dds_interface or None)
    hand.set_gripper_targets(0.0, 0.0)
    print("[SONIC] Dex1 ready — replaying hand_cmd[0] / hand_cmd[6]", flush=True)
    return hand


def shutdown_dex1_hand(hand) -> None:
    if hand is None:
        return
    try:
        hand.set_gripper_targets(0.0, 0.0)
        time.sleep(0.1)
    except Exception as exc:
        print(f"[SONIC] Dex1 open-on-exit failed: {exc}", flush=True)
    print("[SONIC] Dex1 shutdown complete", flush=True)


def create_hand_driver(eef: str, dds_interface: str, sonic_root: Path) -> Any | None:
    """Return ``(kind, driver)`` matching Psi0 hand DDS setup."""
    if eef in ("", "none"):
        return None
    ensure_eef_import_path(sonic_root)
    if eef == "brainco":
        return ("brainco", create_brainco_hand(dds_interface))
    if eef == "dex1":
        return ("dex1", create_dex1_hand(dds_interface))
    raise ValueError(f"unsupported --eef={eef!r}; use {SUPPORTED_EEF}")


def create_hand_driver_interruptible(
    eef: str,
    dds_interface: str,
    sonic_root: Path,
    *,
    timeout_s: float,
    cancel: Shutdown,
) -> Any | None:
    """Create the DDS hand driver with timeout and Ctrl+C support.

    Upstream Brainco/Dex1 constructors block forever on ``subscriber.Read()``
    until hand state appears on DDS. Run that wait off-thread so SIGINT and
    ``--hand-timeout`` can abort instead of hanging the process.
    """
    if eef in ("", "none"):
        return None

    result: dict[str, Any] = {}
    error: dict[str, BaseException] = {}

    def worker() -> None:
        try:
            result["driver"] = create_hand_driver(eef, dds_interface, sonic_root)
        except BaseException as exc:  # noqa: BLE001 — surface to caller thread
            error["exc"] = exc

    thread = threading.Thread(
        target=worker, name=f"sonic-{eef}-init", daemon=True
    )
    thread.start()
    deadline = time.monotonic() + max(timeout_s, 0.1)
    while thread.is_alive():
        if cancel.requested:
            raise KeyboardInterrupt
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError(
                f"{eef} DDS subscribe timed out after {timeout_s:g}s "
                f"(--dds-interface={dds_interface or 'default'}). "
                "Check hand power / NIC / DDS bridge, or pass --no-hand / --eef none."
            )
        thread.join(min(0.2, remaining))
    if "exc" in error:
        raise error["exc"]
    return result.get("driver")


def send_hand_cmd(driver: Any | None, hand_cmd: np.ndarray) -> None:
    """Publish one frame of hand action. Brainco keeps full 6D×2 (no 2D collapse)."""
    if driver is None:
        return
    kind, hand = driver
    cmd = np.asarray(hand_cmd, dtype=np.float64).reshape(-1)
    if kind == "brainco":
        targets = np.zeros(12, dtype=np.float64)
        targets[: min(12, cmd.size)] = cmd[: min(12, cmd.size)]
        # Direct 12D write — same DDS topics as Psi0, without set_2d_targets().
        hand.set_hand_targets(targets)
    elif kind == "dex1":
        left = float(cmd[0]) if cmd.size >= 1 else 0.0
        right = float(cmd[6] if cmd.size >= 7 else (cmd[1] if cmd.size >= 2 else 0.0))
        hand.set_gripper_targets(left, right)


def shutdown_hand_driver(driver: Any | None) -> None:
    if driver is None:
        return
    kind, hand = driver
    if kind == "brainco":
        shutdown_brainco_hand(hand)
    elif kind == "dex1":
        shutdown_dex1_hand(hand)


class Publisher:
    """Use the PUB wire protocol with subscription notifications from XPUB."""

    def __init__(self, socket, zmq, packer, cancel: Shutdown):
        self.socket = socket
        self.zmq = zmq
        self.packer = packer
        self.cancel = cancel
        self.subscriptions: set[bytes] = set()
        self.idle = packer.build_planner_message(
            mode=0, movement=[0., 0., 0.], facing=[1., 0., 0.], speed=-1., height=-1.
        )

    def read_subscriptions(self) -> None:
        while True:
            try:
                event = self.socket.recv(self.zmq.DONTWAIT)
            except self.zmq.Again:
                return
            if event[:1] == b"\x01":
                self.subscriptions.add(event[1:])
            else:
                self.subscriptions.discard(event[1:])

    def require_subscribers(self) -> None:
        self.read_subscriptions()
        missing = TOPICS - self.subscriptions
        if missing:
            names = ", ".join(topic.decode() for topic in sorted(missing))
            raise RuntimeError(f"missing SONIC subscriptions ({names}); check zmq_manager host, port and topic")

    def wait_for_subscribers(self) -> bool:
        deadline = time.monotonic() + 5.0
        while not self.cancel.requested:
            self.read_subscriptions()
            if TOPICS <= self.subscriptions:
                return True
            if time.monotonic() >= deadline:
                self.require_subscribers()
                return True
            self.cancel.wait(0.02)
        return False

    def command(self, *, start: bool = False, stop: bool = False, planner: bool = True) -> None:
        self.socket.send(self.packer.build_command_message(start=start, stop=stop, planner=planner))

    def token(self, token: np.ndarray, zero_hands: bool) -> None:
        fields = {"token_state": token.reshape(1, 64)}
        if zero_hands:
            fields.update(left_hand_joints=HAND_ZERO, right_hand_joints=HAND_ZERO)
        self.socket.send(self.packer.pack_pose_message(fields, topic="pose", version=4))

    def warm_up(self, seconds: float) -> None:
        self.command(start=True, planner=True)
        deadline = time.monotonic() + seconds
        while not self.cancel.requested:
            self.require_subscribers()
            self.socket.send(self.idle)
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return
            self.cancel.wait(min(remaining, 1 / 30))

    def finish(self, *, stop: bool, seconds: float) -> None:
        if stop:
            print("[SONIC] Sending stop to deploy", flush=True)
            for _ in range(5):
                self.command(stop=True)
                time.sleep(0.05)
            return
        print("[SONIC] Returning to PLANNER + IDLE and releasing the port", flush=True)
        deadline = time.monotonic() + seconds
        while True:
            self.command(planner=True)
            self.socket.send(self.idle)
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return
            time.sleep(min(remaining, 1 / 30))


def replay_tokens(
    publisher: Publisher,
    tokens: np.ndarray,
    timeline: np.ndarray,
    hand_cmd: np.ndarray,
    hand_driver: Any | None,
    output_count: int,
    args: argparse.Namespace,
) -> None:
    print("[SONIC] Switching to STREAMED_MOTION", flush=True)
    publisher.command(start=True, planner=False)
    if publisher.cancel.wait(0.5):
        return
    # Keep deploy in STREAMED_MOTION during the one-second startup wait.
    publisher.require_subscribers()
    publisher.command(planner=False)
    if publisher.cancel.wait(0.5):
        return
    start = time.monotonic()
    sent = 0
    tick = 0
    while tick < output_count and not publisher.cancel.requested:
        publisher.require_subscribers()
        deadline = start + tick / args.fps
        remaining = deadline - time.monotonic()
        if remaining > 0:
            if publisher.cancel.wait(min(remaining, 0.2)):
                break
            if remaining > 0.2:
                # Keep the stream alive when the operator chooses a low send rate.
                publisher.command(planner=False)
            continue
        if remaining < -0.5:
            raise RuntimeError("playback scheduler stalled for over 0.5 s")
        # After a scheduling delay, advance to the current tick without sending a burst.
        tick = min(max(tick, int((time.monotonic() - start) * args.fps)), output_count - 1)
        source_time = tick * (args.speed / args.fps)
        index = int(np.searchsorted(timeline, source_time + 1e-9, side="right")) - 1
        publisher.token(tokens[index], args.zero_hands)
        send_hand_cmd(hand_driver, hand_cmd[index])
        sent += 1
        tick += 1

    # Leave the final token active for its control interval before changing modes.
    if not publisher.cancel.requested:
        publisher.cancel.wait(min(1 / args.fps, 0.2))
    print(f"[SONIC] Sent {sent}/{output_count} pose packets", flush=True)


def run_network(
    args: argparse.Namespace,
    tokens: np.ndarray | None,
    timeline: np.ndarray | None,
    hand_cmd: np.ndarray | None,
    output_count: int,
) -> int:
    import zmq

    packer = load_packer(args.sonic_root)
    cancel = Shutdown()
    endpoint = f"tcp://{args.zmq_bind}:{args.zmq_port}"
    hand_driver = None

    def request_exit(_signal, _frame):
        cancel.requested = True

    signals = (signal.SIGINT, signal.SIGTERM)
    handlers = [signal.signal(sig, request_exit) for sig in signals]
    try:
        if tokens is not None and hand_cmd is not None and args.eef != "none":
            hand_driver = create_hand_driver_interruptible(
                args.eef,
                args.dds_interface,
                args.sonic_root,
                timeout_s=args.hand_timeout,
                cancel=cancel,
            )
            if cancel.requested:
                return 130
        with zmq.Context() as context, context.socket(zmq.XPUB) as socket:
            socket.sndhwm = 5
            socket.linger = 250
            socket.bind(endpoint)
            print(f"[SONIC] Publisher bound at {endpoint}, waiting for {args.input_type}", flush=True)
            publisher = Publisher(socket, zmq, packer, cancel)
            if publisher.wait_for_subscribers():
                try:
                    print("[SONIC] Starting control in PLANNER + IDLE", flush=True)
                    publisher.warm_up(max(args.warmup_seconds, 2.0))
                    if tokens is not None and timeline is not None and hand_cmd is not None and not cancel.requested:
                        replay_tokens(
                            publisher, tokens, timeline, hand_cmd, hand_driver, output_count, args
                        )
                finally:
                    publisher.finish(stop=args.stop_on_exit, seconds=args.handoff_seconds)
    except zmq.ZMQError as exc:
        raise RuntimeError(f"ZMQ {endpoint}: {exc}") from exc
    finally:
        shutdown_hand_driver(hand_driver)
        for sig, handler in zip(signals, handlers):
            signal.signal(sig, handler)
    return 130 if cancel.requested else 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--data-dir",
        type=Path,
        help="LeRobot v3.0 dataset directory (meta/info.json + parquet)",
    )
    source.add_argument(
        "--sonic-rollout",
        type=Path,
        help="Alias of --data-dir (LeRobot v3 dataset directory)",
    )
    source.add_argument("--episode", type=Path, help="Convert an 885 MCAP to LeRobot v3 then replay")
    source.add_argument("--enable-control", action="store_true", help="Enter PLANNER + IDLE and release the port")
    parser.add_argument("--sonic-root", type=Path, default=SONIC_ROOT, help="GR00T-WholeBodyControl checkout")
    parser.add_argument("--model-dir", type=Path, help="SONIC models for --episode")
    parser.add_argument(
        "--cache-dir",
        type=Path,
        help="Keep the LeRobot v3 dataset generated by --episode (default: temp dir)",
    )
    parser.add_argument("--source-hz", type=float, help="Override the MCAP capture rate during conversion")
    parser.add_argument("--episode-idx", type=int, default=0, help="Episode index inside a LeRobot v3 dataset")
    parser.add_argument("--mode", choices=("token",), default="token")
    parser.add_argument("--input_type", "--input-type", choices=("zmq_manager",), default="zmq_manager")
    parser.add_argument("--zmq_port", "--zmq-port", type=int, default=5556)
    parser.add_argument("--zmq-bind", default="*", help="Publisher bind address (default: all interfaces)")
    parser.add_argument("--no-robot", "--dry-run", action="store_true", help="Validate input and print the send plan only")
    parser.add_argument("--confirm", choices=(CONFIRMATION,), help="Enable real ZMQ publishing")
    parser.add_argument("--start-paused", action="store_true", help="Wait for Enter before binding or starting control")
    parser.add_argument("--start-frame", type=int, default=0, help="First row of token_state (0-based)")
    parser.add_argument("--speed", type=float, default=1.0, help="Playback speed multiplier")
    parser.add_argument("--fps", type=float, default=TOKEN_HZ, help="ZMQ pose packets per second (default: 50)")
    parser.add_argument("--warmup-seconds", type=float, default=2.0,
                        help="Time in PLANNER + IDLE before streaming (minimum: 2 s)")
    parser.add_argument("--handoff-seconds", type=float, default=2.0, help="Time to send IDLE before closing")
    parser.add_argument("--stop-on-exit", action="store_true", help="Send stop instead of leaving deploy in PLANNER + IDLE")
    parser.add_argument("--zero-hands", action="store_true",
                        help="Also send two zeroed 7D Dex3 targets on the ZMQ pose topic")
    parser.add_argument(
        "--eef",
        choices=SUPPORTED_EEF,
        default=None,
        help=(
            "DDS hand replay like Psi0 replay_real.py: brainco (raw 12D L6+R6, "
            "no 2D broadcast), dex1 (1D+1D), or none. Default: dataset eef, else none"
        ),
    )
    parser.add_argument(
        "--dds-interface",
        default="enp7s0",
        help="NIC for Brainco/Dex1 DDS (Psi0 default often enp4s0; match robot bridge)",
    )
    parser.add_argument(
        "--no-hand",
        action="store_true",
        help="Disable DDS hand replay even if dataset has hand joints / eef=brainco|dex1",
    )
    parser.add_argument(
        "--hand-timeout",
        type=float,
        default=20.0,
        help="Seconds to wait for Brainco/Dex1 DDS subscribe before failing (default: 20)",
    )
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    if not 1 <= args.zmq_port <= 65535 or args.start_frame < 0 or args.episode_idx < 0:
        parser.error("port must be in 1..65535; --start-frame/--episode-idx must be nonnegative")
    for option in ("fps", "speed", "warmup_seconds", "handoff_seconds", "source_hz", "hand_timeout"):
        value = getattr(args, option)
        if value is not None and (not math.isfinite(value) or value <= 0):
            parser.error(f"--{option.replace('_', '-')} must be positive and finite")

    dry_run = args.no_robot or args.confirm is None
    tokens = timeline = hand_cmd = None
    output_count = 0
    try:
        from utils.lerobot_v3_sonic import ensure_pyarrow_for_lerobot_v3

        ensure_pyarrow_for_lerobot_v3()
        if not args.enable_control:
            def _load_from(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, str, Path]:
                tok, tim, hand, dataset_eef = load_rollout(path, episode_idx=args.episode_idx)
                return tok, tim, hand, dataset_eef, path

            if args.data_dir is not None:
                tokens, timeline, hand_cmd, dataset_eef, path = _load_from(args.data_dir)
            elif args.sonic_rollout is not None:
                tokens, timeline, hand_cmd, dataset_eef, path = _load_from(args.sonic_rollout)
            elif args.cache_dir is not None:
                tokens, timeline, hand_cmd, dataset_eef, path = _load_from(
                    generate_rollout(args, args.cache_dir)
                )
            else:
                with TemporaryDirectory(prefix="sonic_token_") as temp_dir:
                    tokens, timeline, hand_cmd, dataset_eef, path = _load_from(
                        generate_rollout(args, Path(temp_dir))
                    )
            if args.start_frame >= len(tokens):
                raise ValueError(f"--start-frame must be less than {len(tokens)}")
            if args.no_hand:
                args.eef = "none"
            elif args.eef is None:
                args.eef = dataset_eef if dataset_eef in SUPPORTED_EEF else "none"
            print(
                f"[SONIC] {path} | ep={args.episode_idx} | token_state {tokens.shape} | "
                f"hand_cmd {hand_cmd.shape} | eef={args.eef}",
                flush=True,
            )
            tokens = tokens[args.start_frame:]
            timeline = timeline[args.start_frame:] - timeline[args.start_frame]
            hand_cmd = hand_cmd[args.start_frame:]
            output_count = math.ceil(timeline[-1] * args.fps / args.speed - 1e-9) + 1
            print(f"[SONIC] {output_count} pose packets at {args.fps:g} Hz, speed {args.speed:g}x, "
                  f"starting at token row {args.start_frame}", flush=True)
            if args.eef != "none":
                active = int(np.any(np.abs(hand_cmd) > 1e-6, axis=1).sum())
                print(f"[SONIC] Hand DDS replay enabled ({active}/{len(hand_cmd)} nonzero frames)", flush=True)
        else:
            args.eef = args.eef or "none"
        if dry_run:
            print("[SONIC] Dry-run | ZMQ inactive. Use --confirm REPLAY_SONIC to publish.", flush=True)
            return 0
        if args.start_paused:
            input("[SONIC] Paused. Press Enter to start, or Ctrl+C to exit. ")
        return run_network(args, tokens, timeline, hand_cmd, output_count)
    except KeyboardInterrupt:
        print("[SONIC] Interrupted", flush=True)
        return 130
    except (EOFError, ImportError, KeyError, OSError, RuntimeError, TimeoutError, ValueError, OverflowError) as exc:
        print(f"[SONIC] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
