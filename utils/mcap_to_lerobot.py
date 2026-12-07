#!/usr/bin/env python3
"""Convert R1-A7 MCAP episodes to a LeRobot v2.1-style dataset.

The generated control vectors keep one gripper value per side:

    observation.state/action = 14 arm joints + [left_gripper, right_gripper]

Images are decoded from MCAP JPEG payloads and encoded as one MP4 per camera.
"""

from __future__ import annotations

import argparse
import base64
import json
import shutil
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from mcap.reader import make_reader

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_MCAP = PROJECT_ROOT / "mcap" / "task_1" / "episode_0000.mcap"
DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "task_1"

MCAP_CAMERA_KEYS = (
    "color_0_head_left",
    "color_1_head_right",
    "color_2_wrist_left",
    "color_3_wrist_right",
)
LEROBOT_VIDEO_KEYS = (
    "observation.images.cam_left_high",
    "observation.images.cam_right_high",
    "observation.images.cam_left_wrist",
    "observation.images.cam_right_wrist",
)

JOINT_NAMES_16 = [
    "kLeftShoulderPitch",
    "kLeftShoulderRoll",
    "kLeftShoulderYaw",
    "kLeftElbow",
    "kLeftWristRoll",
    "kLeftWristPitch",
    "kLeftWristYaw",
    "kRightShoulderPitch",
    "kRightShoulderRoll",
    "kRightShoulderYaw",
    "kRightElbow",
    "kRightWristRoll",
    "kRightWristPitch",
    "kRightWristYaw",
    "kLeftDex1",
    "kRightDex1",
]


def decode_image(record: dict[str, Any]) -> np.ndarray:
    if record.get("encoding") != "jpeg":
        raise ValueError(f"unsupported image encoding: {record.get('encoding')!r}")
    data = record.get("data")
    if not isinstance(data, str):
        raise ValueError("camera JPEG data is missing")
    image = cv2.imdecode(np.frombuffer(base64.b64decode(data), dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("failed to decode JPEG image")
    return image


def load_mcap(path: Path) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"MCAP not found: {path}")

    frames: list[dict[str, Any]] = []
    info: dict[str, Any] = {}
    text: dict[str, Any] = {}
    with path.open("rb") as stream:
        for _, channel, message in make_reader(stream).iter_messages():
            if channel.topic not in {"/episode/meta", "/whole_body/frame"}:
                continue
            payload = json.loads(message.data.decode("utf-8"))
            if channel.topic == "/episode/meta":
                info = payload.get("info", {})
                text = payload.get("text", {})
            else:
                frames.append(payload)

    if not frames:
        raise ValueError("MCAP contains no /whole_body/frame messages")
    frames.sort(key=lambda frame: int(frame.get("idx", 0)))
    return frames, info, text


def vector_16(section: dict[str, Any], q_key: str, hand_key: str) -> np.ndarray:
    """Return 14 arm values plus one left/right gripper value."""
    q = np.asarray(section.get(q_key, []), dtype=np.float32).reshape(-1)
    arms = np.asarray(section.get("arms", []), dtype=np.float32).reshape(-1)
    hand = np.asarray(section.get(hand_key, []), dtype=np.float32).reshape(-1)

    if arms.size >= 14:
        arm_values = arms[:14]
    elif q.size >= 14:
        arm_values = q[:14]
    else:
        raise ValueError(f"{q_key}/arms has too few values: q={q.size}, arms={arms.size}")

    if hand.size >= 2:
        hand_values = hand[:2]
    elif q.size >= 16:
        hand_values = q[14:16]
    else:
        raise ValueError(f"{hand_key} has too few values: hand={hand.size}, q={q.size}")

    return np.concatenate([arm_values, hand_values]).astype(np.float32, copy=False)


def frame_timestamp(frame: dict[str, Any], first_ns: int | None, fallback_index: int, fps: float) -> float:
    try:
        timestamp_ns = int(frame.get("sample_time_ns", 0))
    except (TypeError, ValueError):
        timestamp_ns = 0
    if timestamp_ns > 0 and first_ns is not None:
        return float((timestamp_ns - first_ns) / 1e9)
    return float(fallback_index / max(fps, 1e-6))


def write_parquet(
    path: Path,
    frames: list[dict[str, Any]],
    episode_index: int,
    task_index: int,
    fps: float,
    global_start: int,
) -> tuple[np.ndarray, np.ndarray]:
    first_ns = None
    for frame in frames:
        try:
            value = int(frame.get("sample_time_ns", 0))
        except (TypeError, ValueError):
            value = 0
        if value > 0:
            first_ns = value
            break

    states: list[np.ndarray] = []
    actions: list[np.ndarray] = []
    timestamps: list[float] = []
    frame_indices: list[int] = []
    episode_indices: list[int] = []
    global_indices: list[int] = []
    task_indices: list[int] = []

    for row, frame in enumerate(frames):
        states.append(vector_16(frame.get("states", {}), "robot_q_current", "hand_state"))
        actions.append(vector_16(frame.get("actions", {}), "robot_q_desired", "hand_cmd"))
        timestamps.append(frame_timestamp(frame, first_ns, row, fps))
        frame_indices.append(row)
        episode_indices.append(episode_index)
        global_indices.append(global_start + row)
        task_indices.append(task_index)

    schema = pa.schema(
        [
            pa.field("observation.state", pa.list_(pa.float32(), 16)),
            pa.field("action", pa.list_(pa.float32(), 16)),
            pa.field("timestamp", pa.float32()),
            pa.field("frame_index", pa.int64()),
            pa.field("episode_index", pa.int64()),
            pa.field("index", pa.int64()),
            pa.field("task_index", pa.int64()),
        ]
    )
    table = pa.Table.from_arrays(
        [
            pa.array([value.tolist() for value in states], type=pa.list_(pa.float32(), 16)),
            pa.array([value.tolist() for value in actions], type=pa.list_(pa.float32(), 16)),
            pa.array(timestamps, type=pa.float32()),
            pa.array(frame_indices, type=pa.int64()),
            pa.array(episode_indices, type=pa.int64()),
            pa.array(global_indices, type=pa.int64()),
            pa.array(task_indices, type=pa.int64()),
        ],
        schema=schema,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, path)
    return np.stack(states), np.stack(actions)


def write_videos(
    root: Path,
    frames: list[dict[str, Any]],
    episode_index: int,
    fps: float,
    chunks_size: int,
) -> dict[str, tuple[int, int]]:
    video_specs: dict[str, tuple[int, int]] = {}
    writers: dict[str, cv2.VideoWriter] = {}
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    episode_chunk = episode_index // max(chunks_size, 1)

    try:
        for camera_key, video_key in zip(MCAP_CAMERA_KEYS, LEROBOT_VIDEO_KEYS):
            first = decode_image(frames[0]["colors"][camera_key])
            height, width = first.shape[:2]
            video_specs[video_key] = (height, width)
            path = root / "videos" / f"chunk-{episode_chunk:03d}" / video_key / f"episode_{episode_index:06d}.mp4"
            path.parent.mkdir(parents=True, exist_ok=True)
            writer = cv2.VideoWriter(str(path), fourcc, float(fps), (width, height))
            if not writer.isOpened():
                raise RuntimeError(f"failed to open video writer: {path}")
            writers[video_key] = writer
            writer.write(first)

        for frame in frames[1:]:
            colors = frame.get("colors", {})
            for camera_key, video_key in zip(MCAP_CAMERA_KEYS, LEROBOT_VIDEO_KEYS):
                writers[video_key].write(decode_image(colors[camera_key]))
    finally:
        for writer in writers.values():
            writer.release()

    return video_specs


def array_stats(values: np.ndarray) -> dict[str, Any]:
    values = np.asarray(values, dtype=np.float64)
    return {
        "min": values.min(axis=0).tolist(),
        "max": values.max(axis=0).tolist(),
        "mean": values.mean(axis=0).tolist(),
        "std": values.std(axis=0).tolist(),
        "count": [int(values.shape[0])],
        "q01": np.quantile(values, 0.01, axis=0).tolist(),
        "q10": np.quantile(values, 0.10, axis=0).tolist(),
        "q50": np.quantile(values, 0.50, axis=0).tolist(),
        "q90": np.quantile(values, 0.90, axis=0).tolist(),
        "q99": np.quantile(values, 0.99, axis=0).tolist(),
    }


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))


def build_info(
    total_episodes: int,
    total_frames: int,
    total_tasks: int,
    fps: float,
    video_specs: dict[str, tuple[int, int]],
    chunks_size: int,
) -> dict[str, Any]:
    features: dict[str, Any] = {
        "observation.state": {"dtype": "float32", "shape": [16], "names": [JOINT_NAMES_16]},
        "action": {"dtype": "float32", "shape": [16], "names": [JOINT_NAMES_16]},
    }
    for key in LEROBOT_VIDEO_KEYS:
        height, width = video_specs[key]
        features[key] = {
            "dtype": "video",
            "shape": [height, width, 3],
            "names": ["height", "width", "channel"],
            "info": {
                "video.height": height,
                "video.width": width,
                "video.codec": "mp4v",
                "video.pix_fmt": "yuv420p",
                "video.is_depth_map": False,
                "video.fps": fps,
                "video.channels": 3,
                "has_audio": False,
            },
        }
    features.update(
        {
            "timestamp": {"dtype": "float32", "shape": [1], "names": None},
            "frame_index": {"dtype": "int64", "shape": [1], "names": None},
            "episode_index": {"dtype": "int64", "shape": [1], "names": None},
            "index": {"dtype": "int64", "shape": [1], "names": None},
            "task_index": {"dtype": "int64", "shape": [1], "names": None},
        }
    )
    total_chunks = (max(total_episodes, 1) + max(chunks_size, 1) - 1) // max(chunks_size, 1)
    return {
        "codebase_version": "v2.1",
        "robot_type": "Unitree_R1_A7_Dex1",
        "total_episodes": total_episodes,
        "total_frames": total_frames,
        "total_tasks": total_tasks,
        "chunks_size": chunks_size,
        "fps": int(fps) if float(fps).is_integer() else fps,
        "splits": {"train": f"0:{total_episodes}"},
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
        "features": features,
        "total_chunks": total_chunks,
        "total_videos": total_episodes * len(LEROBOT_VIDEO_KEYS),
    }


def discover_mcap_paths(path: Path) -> list[Path]:
    if path.is_file():
        return [path]
    if path.is_dir():
        paths = sorted(path.glob("*.mcap"))
        if paths:
            return paths
        raise FileNotFoundError(f"no .mcap files found in directory: {path}")
    raise FileNotFoundError(f"MCAP path not found: {path}")


def convert(args: argparse.Namespace) -> None:
    mcap_input = Path(args.mcap).expanduser().resolve()
    mcap_paths = discover_mcap_paths(mcap_input)
    output = Path(args.output).expanduser().resolve()
    if output.exists() and args.overwrite:
        shutil.rmtree(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"output directory is not empty: {output}; use --overwrite")

    chunks_size = int(args.chunks_size)
    expected_order = list(MCAP_CAMERA_KEYS)
    base_episode_index = int(args.episode_index)
    global_start = 0
    dataset_fps: float | None = None
    video_specs: dict[str, tuple[int, int]] | None = None
    all_states: list[np.ndarray] = []
    all_actions: list[np.ndarray] = []
    episode_rows: list[dict[str, Any]] = []
    episode_stats_rows: list[dict[str, Any]] = []
    task_to_index: dict[str, int] = {}

    for offset, mcap_path in enumerate(mcap_paths):
        frames, info, text = load_mcap(mcap_path)
        fps = float(args.fps or info.get("frequency_hz", 30.0) or 30.0)
        if dataset_fps is None:
            dataset_fps = fps
        elif abs(dataset_fps - fps) > 1e-6:
            raise ValueError(f"mixed FPS is not supported: {dataset_fps} vs {fps} in {mcap_path}")

        actual_order = info.get("camera_order")
        if actual_order is not None and actual_order != expected_order:
            raise ValueError(f"unexpected camera_order in {mcap_path}: {actual_order}; expected {expected_order}")

        episode_index = base_episode_index + offset
        task = str(args.task or text.get("goal") or "")
        if task not in task_to_index:
            task_to_index[task] = len(task_to_index)
        task_index = task_to_index[task]
        episode_chunk = episode_index // max(chunks_size, 1)
        parquet_path = output / "data" / f"chunk-{episode_chunk:03d}" / f"episode_{episode_index:06d}.parquet"
        states, actions = write_parquet(parquet_path, frames, episode_index, task_index, fps, global_start)
        current_video_specs = write_videos(output, frames, episode_index, fps, chunks_size)
        if video_specs is None:
            video_specs = current_video_specs
        elif video_specs != current_video_specs:
            raise ValueError(f"video shape changed in {mcap_path}: {current_video_specs} != {video_specs}")

        episode_stats = {"observation.state": array_stats(states), "action": array_stats(actions)}
        episode_rows.append({"episode_index": episode_index, "tasks": [task], "length": len(frames)})
        episode_stats_rows.append({"episode_index": episode_index, "stats": episode_stats})
        all_states.append(states)
        all_actions.append(actions)
        global_start += len(frames)

        print(f"[Convert] episode={episode_index:06d} frames={len(frames)} mcap={mcap_path.name}")

    assert dataset_fps is not None and video_specs is not None
    total_frames = int(sum(values.shape[0] for values in all_states))
    stats = {
        "observation.state": array_stats(np.concatenate(all_states, axis=0)),
        "action": array_stats(np.concatenate(all_actions, axis=0)),
    }
    task_rows = [
        {"task_index": task_index, "task": task}
        for task, task_index in sorted(task_to_index.items(), key=lambda item: item[1])
    ]

    write_json(
        output / "meta" / "info.json",
        build_info(len(mcap_paths), total_frames, len(task_rows), dataset_fps, video_specs, chunks_size),
    )
    write_jsonl(output / "meta" / "tasks.jsonl", task_rows)
    write_jsonl(output / "meta" / "episodes.jsonl", episode_rows)
    write_json(output / "meta" / "stats.json", stats)
    write_jsonl(output / "meta" / "episodes_stats.jsonl", episode_stats_rows)

    print(f"[Convert] input: {mcap_input}")
    print(f"[Convert] output: {output}")
    print(f"[Convert] episodes={len(mcap_paths)}, frames={total_frames}, fps={dataset_fps:.3f}")
    print("[Convert] vectors: observation.state/action = 14 arm joints + 2 gripper values")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mcap", default=str(DEFAULT_MCAP), help="Input .mcap file or directory containing .mcap files")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT), help="Output LeRobot dataset root")
    parser.add_argument("--episode-index", type=int, default=0, help="First output episode index")
    parser.add_argument("--chunks-size", type=int, default=1000, help="LeRobot episodes per chunk")
    parser.add_argument("--fps", type=float, default=None, help="Override FPS; default reads MCAP metadata")
    parser.add_argument("--task", default="", help="Override task text for all episodes")
    parser.add_argument("--overwrite", action="store_true", help="Delete output directory before converting")
    return parser


def main() -> None:
    convert(build_parser().parse_args())


if __name__ == "__main__":
    main()
