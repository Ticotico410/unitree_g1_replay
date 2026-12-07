#!/usr/bin/env python3
"""Convert Unitree G1 LeRobot v3 datasets into SONIC LeRobot v3 for local replay.

Reads HuggingFace Unitree exports that store:
  ``action.frame_axis[24,3]``, ``observation.state.robot_q_current[36]``,
  ``action.robot_wrist_ref[6]``, ``action.hand[12]``

and writes the same SONIC schema as ``885_to_sonic_convert.py``:
  ``action.motion_token[64]``, ``teleop.*_hand_joints[6]``,
  ``observation.robot_qpos[36]``, ``observation.smpl_joints[72]``.

Output is loadable by ``replay.py --replay sonic`` and ``replay_real_sonic.py``.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

_REPO_ROOT = Path(__file__).resolve().parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from utils.lerobot_cameras import write_camera_source
from utils.lerobot_v3_sonic import ensure_pyarrow_for_lerobot_v3

import importlib

_convert = importlib.import_module("885_to_sonic_convert")

SONIC_ROOT = _convert.SONIC_ROOT
DEFAULT_INPUT = (
    _REPO_ROOT.parent.parent
    / "datasets/data_convert"
    / "G1_WBT_SMPL_Brainco_Walk_To_Table_Put_Cups_And_Rack_Plates_In_Dishwasher"
)

REQUIRED_COLUMNS = (
    "action.frame_axis",
    "observation.state.robot_q_current",
    "action.robot_wrist_ref",
    "action.hand",
    "timestamp",
    "frame_index",
)


def _parse_episode_spec(spec: str, total_episodes: int) -> list[int]:
    """Parse ``0``, ``0,2,5``, ``0-3``, or ``all`` into episode indices."""
    text = spec.strip().lower()
    if text in ("all", "*"):
        return list(range(total_episodes))
    out: list[int] = []
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            left, right = part.split("-", 1)
            start, end = int(left), int(right)
            if end < start:
                raise ValueError(f"invalid episode range {part!r}")
            out.extend(range(start, end + 1))
        else:
            out.append(int(part))
    if not out:
        raise ValueError(f"empty episode selection: {spec!r}")
    bad = [idx for idx in out if idx < 0 or idx >= total_episodes]
    if bad:
        raise ValueError(f"episode index out of range [0,{total_episodes}): {bad}")
    # Preserve order, drop duplicates.
    seen: set[int] = set()
    unique: list[int] = []
    for idx in out:
        if idx not in seen:
            seen.add(idx)
            unique.append(idx)
    return unique


def _fixed_list_column(table, name: str) -> np.ndarray:
    column = table[name]
    values = [np.asarray(column[i].as_py(), dtype=np.float64) for i in range(table.num_rows)]
    return np.stack(values, axis=0)


def load_unitree_episode_meta(dataset_dir: Path) -> tuple[dict, object]:
    info_path = dataset_dir / "meta" / "info.json"
    if not info_path.is_file():
        raise FileNotFoundError(f"missing {info_path}")
    info = json.loads(info_path.read_text())
    features = info.get("features") or {}
    missing = [key for key in REQUIRED_COLUMNS if key not in features]
    if missing:
        raise ValueError(f"{dataset_dir}: missing features {missing}")
    episode_files = sorted((dataset_dir / "meta" / "episodes").rglob("*.parquet"))
    if not episode_files:
        raise FileNotFoundError(f"{dataset_dir}: no meta/episodes/*.parquet")
    ensure_pyarrow_for_lerobot_v3()
    episodes = pq.read_table(episode_files[0])
    for path in episode_files[1:]:
        episodes = pa_concat(episodes, pq.read_table(path))
    return info, episodes


def pa_concat(left, right):
    import pyarrow as pa

    return pa.concat_tables([left, right])


def load_unitree_episode_arrays(
    dataset_dir: Path,
    episode_idx: int,
    info: dict,
    episodes,
) -> dict[str, np.ndarray | list | str | float]:
    ensure_pyarrow_for_lerobot_v3()
    row = None
    for i in range(episodes.num_rows):
        if int(episodes["episode_index"][i].as_py()) == episode_idx:
            row = i
            break
    if row is None:
        raise ValueError(f"episode {episode_idx} not found in {dataset_dir}")

    chunk = int(episodes["data/chunk_index"][row].as_py())
    file_index = int(episodes["data/file_index"][row].as_py())
    length = int(episodes["length"][row].as_py())

    data_path_tmpl = info.get("data_path", "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet")
    parquet_path = dataset_dir / data_path_tmpl.format(chunk_index=chunk, file_index=file_index)
    if not parquet_path.is_file():
        raise FileNotFoundError(parquet_path)

    table = pq.read_table(parquet_path, columns=list(REQUIRED_COLUMNS) + ["episode_index"])
    epi = np.asarray(table["episode_index"].to_pylist(), dtype=np.int64)
    mask = epi == episode_idx
    if not np.any(mask):
        raise ValueError(f"{parquet_path}: episode {episode_idx} not present")
    local = np.flatnonzero(mask)
    table = table.take(local)
    if length > 0 and table.num_rows != length:
        print(
            f"[SONIC] warning: episode {episode_idx} length meta={length} "
            f"but parquet rows={table.num_rows}",
            flush=True,
        )

    frame_axis = _fixed_list_column(table, "action.frame_axis")
    if frame_axis.ndim == 2 and frame_axis.shape[1] == 72:
        frame_axis = frame_axis.reshape(-1, 24, 3)
    if frame_axis.shape[1:] != (24, 3):
        raise ValueError(f"action.frame_axis expected [N,24,3], got {frame_axis.shape}")
    if not np.all(np.isfinite(frame_axis)):
        raise ValueError(f"episode {episode_idx}: non-finite action.frame_axis")

    robot_q = _fixed_list_column(table, "observation.state.robot_q_current")
    if robot_q.shape[1] < 36:
        raise ValueError(f"robot_q_current dim={robot_q.shape[1]}, expect >=36")
    robot_q = robot_q[:, :36]
    if not np.all(np.isfinite(robot_q)):
        raise ValueError(f"episode {episode_idx}: non-finite robot_q_current")

    wrist = _fixed_list_column(table, "action.robot_wrist_ref")
    if wrist.shape[1] < 6:
        raise ValueError(f"robot_wrist_ref dim={wrist.shape[1]}, expect >=6")
    wrist = wrist[:, :6]

    hand = _fixed_list_column(table, "action.hand")
    if hand.shape[1] < 1:
        raise ValueError("action.hand is empty")
    padded_hand = np.zeros((len(hand), 12), dtype=np.float64)
    cols = min(12, hand.shape[1])
    padded_hand[:, :cols] = hand[:, :cols]

    timestamp_s = np.asarray(table["timestamp"].to_pylist(), dtype=np.float64).reshape(-1)
    frame_index = np.asarray(table["frame_index"].to_pylist(), dtype=np.int64).reshape(-1)
    # Store source timestamps in ns for episode metadata / alignment.
    if np.all(np.isfinite(timestamp_s)):
        timestamps_ns = np.round(np.maximum(timestamp_s, 0.0) * 1e9).astype(np.int64)
    else:
        timestamps_ns = np.zeros(len(frame_index), dtype=np.int64)

    fps = float(info.get("fps") or 30.0)
    robot_type = str(info.get("robot_type") or "")
    eef = "brainco" if "brainco" in robot_type.lower() else "brainco"

    return {
        "poses": [frame_axis[i] for i in range(len(frame_axis))],
        "robot_q_source": [robot_q[i] for i in range(len(robot_q))],
        "wrist_ref_source": [wrist[i] for i in range(len(wrist))],
        "hand_cmd_source": [padded_hand[i] for i in range(len(padded_hand))],
        "timestamps": timestamps_ns,
        "indices": frame_index,
        "eef": eef,
        "source_hz_default": fps,
        "source_name": f"episode_{episode_idx:04d}",
        "n_frames": len(frame_axis),
    }


def convert_episode_idx(
    dataset_dir: Path,
    episode_idx: int,
    info: dict,
    episodes,
    sonic_root: Path,
    model_dir: Path | None,
    source_hz: float | None,
    encoder_mode: str,
) -> dict[str, np.ndarray]:
    arrays = load_unitree_episode_arrays(dataset_dir, episode_idx, info, episodes)
    print(
        f"[SONIC] Loading {arrays['source_name']}: "
        f"{arrays['n_frames']} frames @ ~{arrays['source_hz_default']:g} Hz",
        flush=True,
    )
    # Unitree HF often zeros floating-base height; restore via G1 FK before rollout.
    robot_q = _convert.repair_degenerate_base_height(
        np.asarray(arrays["robot_q_source"], dtype=float),
        sonic_root,
    )
    robot_q_source = [robot_q[i] for i in range(len(robot_q))]
    # Prefer dataset fps (Unitree HF is typically 30 Hz). Timestamps often start at 0.0,
    # which would fail the strict ns>0 check inside convert_source_arrays.
    hz = float(source_hz) if source_hz is not None else float(arrays["source_hz_default"])
    pose = _convert.convert_source_arrays(
        poses=arrays["poses"],
        robot_q_source=robot_q_source,
        wrist_ref_source=arrays["wrist_ref_source"],
        hand_cmd_source=arrays["hand_cmd_source"],
        timestamps=arrays["timestamps"],
        indices=arrays["indices"],
        rest=_convert.sonic_rest_joints(sonic_root),
        source_hz=hz,
        sonic_root=sonic_root,
        eef=arrays["eef"],
        source_name=arrays["source_name"],
        default_source_hz=hz,
    )
    return _convert.attach_tokens(pose, sonic_root, model_dir, encoder_mode=encoder_mode)


def default_output_for_episodes(episode_indices: list[int]) -> Path:
    if len(episode_indices) == 1:
        return _REPO_ROOT / "data" / "sonic_demo" / f"episode_{episode_indices[0]:04d}_lerobot_v3"
    return _REPO_ROOT / "data" / "sonic_demo" / "unitree_g1_wbt_lerobot_v3"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT,
        help="Unitree LeRobot v3 dataset root (meta/ + data/)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output SONIC LeRobot v3 directory "
        "(default: data/sonic_demo/episode_XXXX_lerobot_v3)",
    )
    parser.add_argument(
        "--episodes",
        type=str,
        default="0",
        help="Episode selection: 0 | 0,2,5 | 0-3 | all",
    )
    parser.add_argument("--max-episodes", type=int, help="Optional cap after --episodes selection")
    parser.add_argument("--sonic-root", type=Path, default=SONIC_ROOT, help="GR00T-WholeBodyControl root")
    parser.add_argument("--source-hz", type=float, help="Override source fps (default: meta info.json fps)")
    parser.add_argument("--model-dir", type=Path, help="Matched SONIC encoder/decoder folder")
    parser.add_argument(
        "--encoder-mode",
        choices=("smpl", "g1"),
        default="smpl",
        help="SONIC reference input: SMPL joints or recorded G1 qpos",
    )
    parser.add_argument(
        "--per-episode",
        action="store_true",
        help="Write one output dataset per episode (episode_XXXX_lerobot_v3 under --output parent)",
    )
    args = parser.parse_args()

    try:
        dataset_dir = args.input.expanduser().resolve()
        if not dataset_dir.is_dir():
            raise FileNotFoundError(dataset_dir)
        info, episodes = load_unitree_episode_meta(dataset_dir)
        total = int(info.get("total_episodes") or episodes.num_rows)
        episode_indices = _parse_episode_spec(args.episodes, total)
        if args.max_episodes is not None:
            episode_indices = episode_indices[: max(0, int(args.max_episodes))]
        if not episode_indices:
            raise ValueError("no episodes selected")

        out = args.output
        if out is None:
            out = default_output_for_episodes(episode_indices)
        out = out.expanduser().resolve()

        fps = float(info.get("fps") or 30.0)

        if args.per_episode:
            parent = out if out.name == "sonic_demo" or out.is_dir() and not re.search(r"episode_\d+", out.name) else out.parent
            # If user passed a concrete episode dir, use its parent.
            if re.fullmatch(r"episode_\d+_lerobot_v3", out.name):
                parent = out.parent
            for episode_idx in episode_indices:
                print(f"[SONIC] Converting Unitree episode {episode_idx} → LeRobot v3", flush=True)
                fields = convert_episode_idx(
                    dataset_dir,
                    episode_idx,
                    info,
                    episodes,
                    args.sonic_root,
                    args.model_dir,
                    args.source_hz,
                    args.encoder_mode,
                )
                episode_out = parent / f"episode_{episode_idx:04d}_lerobot_v3"
                path = _convert.save_lerobot_v3(episode_out, [fields])
                write_camera_source(
                    path,
                    dataset_dir=dataset_dir,
                    source_episode_indices=[episode_idx],
                    fps=fps,
                )
                tokens = fields["action.motion_token"]
                print(
                    f"[SONIC] {path}: frames={len(tokens)} | action.motion_token {tokens.shape}",
                    flush=True,
                )
            return

        batch: list[dict[str, np.ndarray]] = []
        for episode_idx in episode_indices:
            print(f"[SONIC] Converting Unitree episode {episode_idx} → LeRobot v3", flush=True)
            batch.append(
                convert_episode_idx(
                    dataset_dir,
                    episode_idx,
                    info,
                    episodes,
                    args.sonic_root,
                    args.model_dir,
                    args.source_hz,
                    args.encoder_mode,
                )
            )
        path = _convert.save_lerobot_v3(out, batch)
        write_camera_source(
            path,
            dataset_dir=dataset_dir,
            source_episode_indices=episode_indices,
            fps=fps,
        )
        tokens0 = batch[0]["action.motion_token"]
        print(
            f"[SONIC] {path}: LeRobot v3.0 | episodes={len(batch)} | "
            f"action.motion_token {tokens0.shape} | "
            f"hand=teleop.*_hand_joints[6]",
            flush=True,
        )
    except (ValueError, OSError, RuntimeError, ImportError, KeyError) as exc:
        parser.exit(1, f"[SONIC] {exc}\n")


if __name__ == "__main__":
    main()
