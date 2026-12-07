#!/usr/bin/env python3
"""LeRobot dataset v3.0 writer/loader for 885→SONIC token replay + MuJoCo comparison.

Tabular schema mirrors SONIC exporter fields used by Psi0 replay, but Brainco
hands stay raw 6D per side (``teleop.*_hand_joints`` shape [6]), not Psi0 2D.

Frame-aligned columns live in ``data/...parquet``. MCAP source alignment arrays
(different length from the 50 Hz control timeline) live on the episode row in
``meta/episodes/...parquet``.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

CODEBASE_VERSION = "v3.0"
# Datasets are written with the repo .venv (pyarrow>=21). Conda base often ships
# older Arrow that fails nested parquet with "Repetition level histogram...".
MIN_PYARROW_VERSION = (21, 0, 0)
FPS = 50
G1_QPOS_SIZE = 36
DATA_PATH = "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet"
EPISODES_PATH = "meta/episodes/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet"

# Frame-synced float vector columns written as FixedSizeList.
VECTOR_FEATURES = (
    "action.motion_token",
    "teleop.left_hand_joints",
    "teleop.right_hand_joints",
    "observation.robot_qpos",
    "observation.smpl_joints",
)
SCALAR_FEATURES = ("timestamp", "frame_index", "episode_index", "index", "task_index")
SMPL_JOINT_COUNT = 24


def _feature(dtype: str, shape: list[int], names: list[str] | None = None) -> dict[str, Any]:
    out: dict[str, Any] = {"dtype": dtype, "shape": shape}
    if names is not None:
        out["names"] = names
    return out


def sonic_token_features(*, hand_dim: int = 6) -> dict[str, Any]:
    """Feature schema for body-token + hand DDS + MuJoCo comparison qpos."""
    return {
        "action.motion_token": _feature("float32", [64]),
        "teleop.left_hand_joints": _feature("float32", [hand_dim]),
        "teleop.right_hand_joints": _feature("float32", [hand_dim]),
        "observation.robot_qpos": _feature("float32", [G1_QPOS_SIZE]),
        "observation.smpl_joints": _feature("float32", [SMPL_JOINT_COUNT * 3]),
        "timestamp": _feature("float32", [1]),
        "frame_index": _feature("int64", [1]),
        "episode_index": _feature("int64", [1]),
        "index": _feature("int64", [1]),
        "task_index": _feature("int64", [1]),
    }


def _pyarrow_version_tuple() -> tuple[int, int, int]:
    parts = []
    for piece in str(pa.__version__).split(".")[:3]:
        digits = "".join(ch for ch in piece if ch.isdigit())
        parts.append(int(digits or 0))
    while len(parts) < 3:
        parts.append(0)
    return parts[0], parts[1], parts[2]


def ensure_pyarrow_for_lerobot_v3() -> None:
    """Fail fast with an actionable message when Arrow is too old to read v3 parquet."""
    version = _pyarrow_version_tuple()
    if version >= MIN_PYARROW_VERSION:
        return
    raise ImportError(
        f"pyarrow {pa.__version__} cannot read SONIC LeRobot v3 parquet "
        f"(need >={'.'.join(map(str, MIN_PYARROW_VERSION))}). "
        "You are likely on conda base. Use the repo venv:\n"
        "  cd unitree_g1_replay && source .venv/bin/activate"
    )


def _read_parquet(path: Path, **kwargs):
    ensure_pyarrow_for_lerobot_v3()
    try:
        return pq.read_table(path, **kwargs)
    except OSError as exc:
        message = str(exc)
        if "Repetition level histogram" in message or "histogram size mismatch" in message:
            raise OSError(
                f"{path}: {message}. pyarrow {pa.__version__} is incompatible with this "
                "dataset (written by newer Arrow). "
                "Activate unitree_g1_replay/.venv and retry:\n"
                "  source .venv/bin/activate"
            ) from exc
        raise


def _as_eef_str(value: Any, default: str = "brainco") -> str:
    if value is None:
        return default
    array = np.asarray(value)
    if array.shape == ():
        text = str(array.item())
    else:
        text = str(value)
    text = text.strip().lower()
    return text if text and text != "none" else default


def hand_cmd_to_lr6(hand_cmd: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Split [N,12] Brainco hand_cmd into left/right 6D (no 2D collapse)."""
    hand = np.asarray(hand_cmd, dtype=np.float32)
    if hand.ndim != 2 or hand.shape[1] != 12:
        raise ValueError(f"hand_cmd must be [N,12], got {hand.shape}")
    return hand[:, :6].copy(), hand[:, 6:12].copy()


def fields_to_episode_arrays(fields: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Map ``convert_with_tokens`` fields to LeRobot frame columns."""
    tokens = np.asarray(fields["action.motion_token"], dtype=np.float32)
    if tokens.ndim != 2 or tokens.shape[1] != 64:
        raise ValueError(f"action.motion_token must be [N,64], got {tokens.shape}")
    n = len(tokens)
    time_s = np.asarray(fields.get("time_s", np.arange(n) / FPS), dtype=np.float64).reshape(-1)
    if time_s.shape != (n,):
        raise ValueError("time_s length must match tokens")
    hand = np.asarray(fields.get("hand_cmd", np.zeros((n, 12), dtype=np.float32)), dtype=np.float32)
    if hand.shape != (n, 12):
        padded = np.zeros((n, 12), dtype=np.float32)
        cols = min(12, hand.shape[1] if hand.ndim == 2 else 0)
        if hand.ndim == 2 and hand.shape[0] == n and cols:
            padded[:, :cols] = hand[:, :cols]
        hand = padded
    left, right = hand_cmd_to_lr6(hand)
    qpos = np.asarray(
        fields.get("robot_qpos", np.zeros((n, G1_QPOS_SIZE), dtype=np.float32)),
        dtype=np.float32,
    )
    if qpos.shape != (n, G1_QPOS_SIZE):
        raise ValueError(f"robot_qpos must be [N,{G1_QPOS_SIZE}], got {qpos.shape}")
    smpl = np.asarray(
        fields.get("smpl_joints", np.zeros((n, SMPL_JOINT_COUNT, 3), dtype=np.float32)),
        dtype=np.float32,
    )
    if smpl.ndim == 2 and smpl.shape == (n, SMPL_JOINT_COUNT * 3):
        smpl = smpl.reshape(n, SMPL_JOINT_COUNT, 3)
    if smpl.shape != (n, SMPL_JOINT_COUNT, 3):
        raise ValueError(f"smpl_joints must be [N,{SMPL_JOINT_COUNT},3], got {smpl.shape}")
    return {
        "action.motion_token": tokens,
        "teleop.left_hand_joints": left,
        "teleop.right_hand_joints": right,
        "observation.robot_qpos": np.ascontiguousarray(qpos),
        "observation.smpl_joints": np.ascontiguousarray(smpl.reshape(n, SMPL_JOINT_COUNT * 3)),
        "timestamp": time_s.astype(np.float32).reshape(n, 1),
        "frame_index": np.arange(n, dtype=np.int64).reshape(n, 1),
    }


def _source_alignment(fields: dict[str, np.ndarray]) -> dict[str, list[Any]]:
    source_time = np.asarray(fields.get("source_time_s", []), dtype=np.float64).reshape(-1)
    source_frame = np.asarray(fields.get("source_frame_index", []), dtype=np.int64).reshape(-1)
    source_ns = np.asarray(fields.get("source_sample_time_ns", []), dtype=np.int64).reshape(-1)
    if source_time.size and (source_frame.size != source_time.size or source_ns.size != source_time.size):
        raise ValueError("source_time_s / source_frame_index / source_sample_time_ns length mismatch")
    return {
        "source_time_s": source_time.tolist(),
        "source_frame_index": source_frame.tolist(),
        "source_sample_time_ns": source_ns.tolist(),
    }


def write_lerobot_v3_dataset(
    output_dir: Path,
    episode_fields: list[dict[str, np.ndarray]],
    *,
    fps: int = FPS,
    robot_type: str = "unitree_g1",
    eef: str = "brainco",
    task: str = "885_mcap_to_sonic",
    overwrite: bool = True,
) -> Path:
    """Write one LeRobot v3.0 dataset directory from convert_with_tokens outputs."""
    if not episode_fields:
        raise ValueError("need at least one episode")
    output_dir = Path(output_dir).expanduser().resolve()
    if output_dir.exists():
        if not overwrite:
            raise FileExistsError(f"dataset exists: {output_dir}")
        shutil.rmtree(output_dir)
    data_dir = output_dir / "data" / "chunk-000"
    ep_dir = output_dir / "meta" / "episodes" / "chunk-000"
    data_dir.mkdir(parents=True)
    ep_dir.mkdir(parents=True)

    hand_dim = 6
    features = sonic_token_features(hand_dim=hand_dim)
    columns: dict[str, list[np.ndarray]] = {key: [] for key in features}
    episode_rows: list[dict[str, Any]] = []
    cursor = 0
    for episode_index, fields in enumerate(episode_fields):
        arrays = fields_to_episode_arrays(fields)
        n = len(arrays["action.motion_token"])
        for key in VECTOR_FEATURES:
            columns[key].append(arrays[key])
        columns["timestamp"].append(arrays["timestamp"])
        columns["frame_index"].append(arrays["frame_index"])
        columns["episode_index"].append(np.full((n, 1), episode_index, dtype=np.int64))
        columns["index"].append(np.arange(cursor, cursor + n, dtype=np.int64).reshape(n, 1))
        columns["task_index"].append(np.zeros((n, 1), dtype=np.int64))
        episode_rows.append(
            {
                "episode_index": episode_index,
                "tasks": [task],
                "length": n,
                "dataset_from_index": cursor,
                "dataset_to_index": cursor + n,
                "data/chunk_index": 0,
                "data/file_index": 0,
                "eef": _as_eef_str(fields.get("eef", eef), default=eef),
                "sonic_policy": str(np.asarray(fields.get("encoder_variant", "release")).item()),
                **_source_alignment(fields),
            }
        )
        cursor += n

    table_data = {key: np.concatenate(parts, axis=0) for key, parts in columns.items()}
    arrow_cols = {}
    for key, values in table_data.items():
        if key in SCALAR_FEATURES:
            arrow_cols[key] = pa.array(values.reshape(-1))
        else:
            arrow_cols[key] = pa.FixedSizeListArray.from_arrays(
                pa.array(values.reshape(-1)), list_size=int(values.shape[1])
            )
    pq.write_table(pa.table(arrow_cols), data_dir / "file-000.parquet", compression="zstd")

    ep_table = pa.table(
        {
            "episode_index": pa.array([row["episode_index"] for row in episode_rows], type=pa.int64()),
            "length": pa.array([row["length"] for row in episode_rows], type=pa.int64()),
            "dataset_from_index": pa.array(
                [row["dataset_from_index"] for row in episode_rows], type=pa.int64()
            ),
            "dataset_to_index": pa.array(
                [row["dataset_to_index"] for row in episode_rows], type=pa.int64()
            ),
            "data/chunk_index": pa.array(
                [row["data/chunk_index"] for row in episode_rows], type=pa.int64()
            ),
            "data/file_index": pa.array(
                [row["data/file_index"] for row in episode_rows], type=pa.int64()
            ),
            "tasks": pa.array([row["tasks"] for row in episode_rows], type=pa.list_(pa.string())),
            "eef": pa.array([row["eef"] for row in episode_rows], type=pa.string()),
            "sonic_policy": pa.array([row["sonic_policy"] for row in episode_rows], type=pa.string()),
            "source_time_s": pa.array(
                [row["source_time_s"] for row in episode_rows], type=pa.list_(pa.float64())
            ),
            "source_frame_index": pa.array(
                [row["source_frame_index"] for row in episode_rows], type=pa.list_(pa.int64())
            ),
            "source_sample_time_ns": pa.array(
                [row["source_sample_time_ns"] for row in episode_rows], type=pa.list_(pa.int64())
            ),
        }
    )
    pq.write_table(ep_table, ep_dir / "file-000.parquet", compression="zstd")

    tasks_table = pa.table(
        {
            "task_index": pa.array([0], type=pa.int64()),
            "task": pa.array([task], type=pa.string()),
        }
    )
    pq.write_table(tasks_table, output_dir / "meta" / "tasks.parquet", compression="zstd")

    info = {
        "codebase_version": CODEBASE_VERSION,
        "robot_type": robot_type,
        "total_episodes": len(episode_fields),
        "total_frames": int(cursor),
        "total_tasks": 1,
        "chunks_size": 1000,
        "fps": int(fps),
        "data_path": DATA_PATH,
        "video_path": None,
        "features": features,
        "data_files_size_in_mb": 100,
        "video_files_size_in_mb": 200,
        "sonic_eef_default": str(eef),
        "sonic_hand_layout": "brainco_raw_6d_per_hand",
        "sonic_qpos_key": "observation.robot_qpos",
    }
    (output_dir / "meta").mkdir(parents=True, exist_ok=True)
    (output_dir / "meta" / "info.json").write_text(
        json.dumps(info, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (output_dir / "meta" / "stats.json").write_text("{}\n", encoding="utf-8")
    return output_dir


def _fixed_list_to_numpy(column: pa.ChunkedArray | pa.Array, *, dtype=np.float32) -> np.ndarray:
    values = column.combine_chunks() if isinstance(column, pa.ChunkedArray) else column
    if pa.types.is_fixed_size_list(values.type):
        width = values.type.list_size
        flat = np.asarray(values.values.to_numpy(zero_copy_only=False), dtype=dtype)
        return flat.reshape(-1, width)
    array = np.asarray(values.to_numpy(zero_copy_only=False))
    if array.dtype == object:
        array = np.stack([np.asarray(item, dtype=dtype) for item in array])
    return np.asarray(array, dtype=dtype)


def _episode_table_row(root: Path, episode_idx: int) -> tuple[dict[str, Any], int, dict[str, Any]]:
    info_path = root / "meta" / "info.json"
    if not info_path.is_file():
        raise FileNotFoundError(f"not a LeRobot dataset (missing meta/info.json): {root}")
    info = json.loads(info_path.read_text(encoding="utf-8"))
    version = str(info.get("codebase_version", ""))
    if not version.startswith("v3"):
        raise ValueError(f"{root}: expected codebase_version v3.x, got {version!r}")

    episodes_path = root / "meta" / "episodes" / "chunk-000" / "file-000.parquet"
    if not episodes_path.is_file():
        matches = sorted((root / "meta" / "episodes").glob("chunk-*/file-*.parquet"))
        if not matches:
            raise FileNotFoundError(f"missing meta/episodes parquet under {root}")
        episodes_path = matches[0]
    episodes = _read_parquet(episodes_path).to_pydict()
    n_ep = len(episodes["episode_index"])
    if episode_idx < 0 or episode_idx >= n_ep:
        raise ValueError(f"episode_idx={episode_idx} out of range [0, {n_ep})")
    indices = list(episodes["episode_index"])
    try:
        row = indices.index(episode_idx)
    except ValueError:
        row = episode_idx
    return episodes, row, info


def load_lerobot_v3_episode(
    data_dir: Path, episode_idx: int = 0
) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    """Load ``(tokens[N,64], time_s[N], hand_cmd[N,12], eef)`` from a v3 dataset."""
    rollout = load_lerobot_v3_comparison(data_dir, episode_idx=episode_idx)
    return rollout["tokens"], rollout["time_s"], rollout["hand_cmd"], rollout["eef"]


def load_lerobot_v3_comparison(data_dir: Path, episode_idx: int = 0) -> dict[str, Any]:
    """Load comparison/replay fields from a LeRobot v3 SONIC dataset episode."""
    root = Path(data_dir).expanduser().resolve()
    episodes, row, info = _episode_table_row(root, episode_idx)
    start = int(episodes["dataset_from_index"][row])
    end = int(episodes["dataset_to_index"][row])
    chunk = int(episodes.get("data/chunk_index", [0])[row])
    file_i = int(episodes.get("data/file_index", [0])[row])
    eef = "none"
    if "eef" in episodes and episodes["eef"][row]:
        eef = str(episodes["eef"][row]).strip().lower() or "none"
    elif info.get("sonic_eef_default"):
        eef = str(info["sonic_eef_default"]).strip().lower() or "none"

    data_path = root / DATA_PATH.format(chunk_index=chunk, file_index=file_i)
    if not data_path.is_file():
        raise FileNotFoundError(f"missing data parquet: {data_path}")

    wanted = [
        "action.motion_token",
        "teleop.left_hand_joints",
        "teleop.right_hand_joints",
        "timestamp",
    ]
    ensure_pyarrow_for_lerobot_v3()
    schema_names = set(pq.read_schema(data_path).names)
    has_qpos = "observation.robot_qpos" in schema_names
    has_smpl = "observation.smpl_joints" in schema_names
    if has_qpos:
        wanted.append("observation.robot_qpos")
    if has_smpl:
        wanted.append("observation.smpl_joints")
    table = _read_parquet(data_path, columns=wanted).slice(start, end - start)

    tokens = _fixed_list_to_numpy(table["action.motion_token"])
    left = _fixed_list_to_numpy(table["teleop.left_hand_joints"])
    right = _fixed_list_to_numpy(table["teleop.right_hand_joints"])
    ts = np.asarray(table["timestamp"].to_numpy(), dtype=np.float64).reshape(-1)
    if tokens.shape[1] != 64:
        raise ValueError(f"motion_token width must be 64, got {tokens.shape}")
    left6 = np.zeros((len(tokens), 6), dtype=np.float32)
    right6 = np.zeros((len(tokens), 6), dtype=np.float32)
    left6[:, : min(6, left.shape[1])] = left[:, : min(6, left.shape[1])]
    right6[:, : min(6, right.shape[1])] = right[:, : min(6, right.shape[1])]
    hand_cmd = np.concatenate([left6, right6], axis=1)
    time_s = ts.copy()
    time_s -= time_s[0]
    if len(time_s) > 1 and np.any(np.diff(time_s) <= 0):
        time_s = np.arange(len(tokens), dtype=np.float64) / float(info.get("fps") or FPS)

    if has_qpos:
        robot_qpos = _fixed_list_to_numpy(table["observation.robot_qpos"])
        if robot_qpos.shape != (len(tokens), G1_QPOS_SIZE):
            raise ValueError(
                f"observation.robot_qpos must be [N,{G1_QPOS_SIZE}], got {robot_qpos.shape}"
            )
    else:
        robot_qpos = np.zeros((len(tokens), G1_QPOS_SIZE), dtype=np.float32)

    if has_smpl:
        smpl_flat = _fixed_list_to_numpy(table["observation.smpl_joints"])
        if smpl_flat.shape != (len(tokens), SMPL_JOINT_COUNT * 3):
            raise ValueError(
                f"observation.smpl_joints must be [N,{SMPL_JOINT_COUNT * 3}], got {smpl_flat.shape}"
            )
        smpl_joints = smpl_flat.reshape(len(tokens), SMPL_JOINT_COUNT, 3)
    else:
        smpl_joints = np.zeros((len(tokens), SMPL_JOINT_COUNT, 3), dtype=np.float32)

    def _list_col(name: str, dtype) -> np.ndarray:
        if name not in episodes:
            return np.asarray([], dtype=dtype)
        value = episodes[name][row]
        if value is None:
            return np.asarray([], dtype=dtype)
        return np.asarray(value, dtype=dtype).reshape(-1)

    return {
        "tokens": tokens.astype(np.float32),
        "time_s": time_s.astype(np.float64),
        "hand_cmd": hand_cmd.astype(np.float32),
        "robot_qpos": robot_qpos.astype(np.float32),
        "smpl_joints": smpl_joints.astype(np.float32),
        "eef": eef,
        "source_time_s": _list_col("source_time_s", np.float64),
        "source_frame_index": _list_col("source_frame_index", np.int64),
        "source_sample_time_ns": _list_col("source_sample_time_ns", np.int64),
    }


def is_lerobot_v3_dataset(path: Path) -> bool:
    info = Path(path) / "meta" / "info.json"
    if not info.is_file():
        return False
    try:
        version = str(json.loads(info.read_text(encoding="utf-8")).get("codebase_version", ""))
    except (OSError, json.JSONDecodeError):
        return False
    return version.startswith("v3")
