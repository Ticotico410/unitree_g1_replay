#!/usr/bin/env python3
"""Replay and inspect R1-A7 LeRobot v2.1 episodes.

The dataset is expected to use the LeRobot v2.1 layout:

    data/<task>/meta/info.json
    data/<task>/data/chunk-XXX/episode_XXXXXX.parquet
    data/<task>/videos/chunk-XXX/<video_key>/episode_XXXXXX.mp4

Default mode is visual-only and never initializes DDS. Real-robot playback
requires both --motion-mode and an explicit confirmation word.
"""

from __future__ import annotations

import argparse
import json
import os
import select
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

SCRIPT_PATH = Path(__file__).resolve()
PROJECT_ROOT = SCRIPT_PATH.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DEFAULT_DATASET_ROOT = PROJECT_ROOT / "data" / "task_1"
DEFAULT_MUJOCO_MODEL = PROJECT_ROOT / "assets" / "r1_a7" / "A7.urdf"
PREVIEW_WINDOW = "R1-A7 LeRobot replay: cameras + mujoco"

PREFERRED_VIDEO_KEYS = (
    "observation.images.cam_left_high",
    "observation.images.cam_right_high",
    "observation.images.cam_left_wrist",
    "observation.images.cam_right_wrist",
)
VIDEO_LABELS = {
    "observation.images.cam_left_high": "high_left",
    "observation.images.cam_right_high": "high_right",
    "observation.images.cam_left_wrist": "wrist_left",
    "observation.images.cam_right_wrist": "wrist_right",
}

MUJOCO_ARM_JOINTS = (
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
)
MUJOCO_HAND_JOINTS = (
    "left_dex1_1_Joint1_1",
    "left_dex1_1_Joint2_1",
    "right_dex1_1_Joint1_1",
    "right_dex1_1_Joint2_1",
)
MUJOCO_BODY_JOINTS = ("waist_yaw_joint",)
MUJOCO_HEAD_JOINTS = ("head_pitch_joint", "head_yaw_joint")
DEX1_SIM_OPEN = 5.5
DEX1_SIM_CLOSE = 0.0
DEX1_MUJOCO_OPEN = 0.0245
DEX1_MUJOCO_CLOSE = 0.0


class PreviewError(RuntimeError):
    """Raised when the requested replay preview cannot be initialized."""


class MujocoReplayError(RuntimeError):
    """Raised when the MuJoCo replay model cannot be initialized."""


@dataclass
class LeRobotEpisode:
    """In-memory metadata and tabular data for one LeRobot episode."""

    root: Path
    episode_index: int
    parquet_path: Path
    video_paths: dict[str, Path]
    frames: list[dict[str, Any]]
    info: dict[str, Any]
    task: str
    fps: float
    video_keys: tuple[str, ...]

    @property
    def name(self) -> str:
        return f"episode_{self.episode_index:06d}"


def opencv_gui_available() -> bool:
    """Return whether this OpenCV build has a HighGUI backend."""
    for line in cv2.getBuildInformation().splitlines():
        if line.strip().startswith("GUI:"):
            return line.split(":", 1)[1].strip().upper() != "NONE"
    return False


class ReplayPreview:
    """Display replay frames through OpenCV or a Matplotlib fallback."""

    def __init__(self, requested_backend: str) -> None:
        self.backend = requested_backend
        self.closed = False
        self.pending_action: str | None = None
        self.figure = None
        self.axes = None
        self.image_artist = None
        self.plt = None

        if self.backend == "auto":
            self.backend = "opencv" if opencv_gui_available() else "matplotlib"
        if self.backend == "opencv" and not opencv_gui_available():
            raise PreviewError(
                "OpenCV was built without GUI support; use "
                "--preview-backend matplotlib or --no-video"
            )
        if self.backend == "matplotlib":
            try:
                import matplotlib.pyplot as plt
            except Exception as exc:
                raise PreviewError(f"failed to import Matplotlib: {exc}") from exc
            self.plt = plt
            self.plt.ion()
        print(f"[Replay] preview backend: {self.backend}")

    @staticmethod
    def _action_for_key(key: str | None) -> str | None:
        if key in {"q", "escape"}:
            return "quit"
        if key in {" ", "space", "enter", "return"}:
            return "pause"
        if key in {"left", "a", "p"}:
            return "left"
        if key in {"right", "d", "n"}:
            return "right"
        return None

    def _on_key(self, event) -> None:
        action = self._action_for_key(event.key)
        if action is not None:
            self.pending_action = action
            if action == "quit":
                self.closed = True

    def _on_close(self, _event) -> None:
        self.closed = True
        self.pending_action = "quit"

    @staticmethod
    def _opencv_action_for_key(key: int) -> str | None:
        if key < 0:
            return None
        low = key & 0xFF
        if low in (ord("q"), 27):
            return "quit"
        if low in (ord(" "), 10, 13):
            return "pause"
        if low in (ord("a"), ord("p")) or key in (81, 65361, 2424832):
            return "left"
        if low in (ord("d"), ord("n")) or key in (83, 65363, 2555904):
            return "right"
        return None

    def show(self, bgr: np.ndarray) -> str | None:
        """Show one BGR frame and return a semantic keyboard action."""
        if self.backend == "opencv":
            try:
                cv2.imshow(PREVIEW_WINDOW, bgr)
                key = cv2.waitKeyEx(1)
            except cv2.error as exc:
                raise PreviewError(f"OpenCV preview failed: {exc}") from exc
            return self._opencv_action_for_key(key)

        assert self.plt is not None
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        try:
            if self.figure is None:
                self.figure, self.axes = self.plt.subplots(num=PREVIEW_WINDOW)
                self.axes.axis("off")
                self.image_artist = self.axes.imshow(rgb)
                self.figure.canvas.mpl_connect("key_press_event", self._on_key)
                self.figure.canvas.mpl_connect("close_event", self._on_close)
                self.plt.show(block=False)
            else:
                self.image_artist.set_data(rgb)
                self.figure.canvas.draw_idle()
            self.plt.pause(0.001)
            if self.figure is not None and not self.plt.fignum_exists(self.figure.number):
                self.closed = True
            action = "quit" if self.closed else self.pending_action
            self.pending_action = None
            return action
        except Exception as exc:
            raise PreviewError(f"Matplotlib preview failed: {exc}") from exc

    def close(self) -> None:
        if self.backend == "opencv":
            try:
                cv2.destroyWindow(PREVIEW_WINDOW)
                cv2.destroyAllWindows()
                for _ in range(5):
                    cv2.waitKey(1)
            except cv2.error:
                pass
        elif self.plt is not None and self.figure is not None:
            self.plt.close(self.figure)


class SuppressNativeStderr:
    """Temporarily silence C/C++ stderr output from video backends."""

    def __enter__(self) -> None:
        self._saved_stderr_fd = os.dup(2)
        self._devnull_fd = os.open(os.devnull, os.O_WRONLY)
        os.dup2(self._devnull_fd, 2)

    def __exit__(self, exc_type, exc, traceback) -> None:
        os.dup2(self._saved_stderr_fd, 2)
        os.close(self._saved_stderr_fd)
        os.close(self._devnull_fd)


class FfmpegVideoStream:
    """Sequential rawvideo reader used when OpenCV cannot decode AV1 videos."""

    def __init__(self, path: Path, width: int, height: int) -> None:
        self.path = path
        self.width = int(width)
        self.height = int(height)
        self.frame_size = self.width * self.height * 3
        self.position = 0
        self.process: subprocess.Popen[bytes] | None = None
        self._start()

    def _start(self) -> None:
        self.close()
        command = [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(self.path),
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-",
        ]
        self.process = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        self.position = 0

    def read(self, frame_index: int) -> np.ndarray:
        if frame_index < self.position:
            self._start()
        assert self.process is not None and self.process.stdout is not None
        while self.position <= frame_index:
            data = self.process.stdout.read(self.frame_size)
            if len(data) != self.frame_size:
                stderr = ""
                if self.process.stderr is not None:
                    stderr = self.process.stderr.read().decode("utf-8", errors="replace").strip()
                raise ValueError(f"ffmpeg failed to decode {self.path} frame {frame_index}: {stderr}")
            frame = np.frombuffer(data, dtype=np.uint8).reshape((self.height, self.width, 3)).copy()
            self.position += 1
        return frame

    def close(self) -> None:
        if self.process is None:
            return
        if self.process.stdout is not None:
            self.process.stdout.close()
        if self.process.stderr is not None:
            self.process.stderr.close()
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=1.0)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        self.process = None


class LeRobotVideoReader:
    """Random-access episode video reader with OpenCV and FFmpeg fallback."""

    def __init__(self, video_paths: dict[str, Path], info: dict[str, Any]) -> None:
        self._captures: dict[str, cv2.VideoCapture] = {}
        self._streams: dict[str, FfmpegVideoStream] = {}
        self._positions: dict[str, int] = {}
        self._video_specs = self._collect_video_specs(info)
        self._using_ffmpeg = False
        for key, path in video_paths.items():
            with SuppressNativeStderr():
                capture = cv2.VideoCapture(str(path))
            if capture.isOpened():
                self._captures[key] = capture
                self._positions[key] = 0
                continue
            capture.release()
            self._open_ffmpeg_stream(key, path)
        self._probe_first_frames(video_paths)
        if self._using_ffmpeg:
            print("[Video] OpenCV cannot decode at least one stream; using FFmpeg rawvideo fallback")

    @staticmethod
    def _collect_video_specs(info: dict[str, Any]) -> dict[str, tuple[int, int]]:
        specs: dict[str, tuple[int, int]] = {}
        for key, feature in info.get("features", {}).items():
            if feature.get("dtype") != "video":
                continue
            shape = feature.get("shape", [])
            if len(shape) >= 2:
                specs[key] = (int(shape[1]), int(shape[0]))
        return specs

    def _open_ffmpeg_stream(self, key: str, path: Path) -> None:
        if key not in self._video_specs:
            raise ValueError(f"missing video shape metadata for {key}; cannot use FFmpeg fallback")
        width, height = self._video_specs[key]
        self._streams[key] = FfmpegVideoStream(path, width, height)
        self._using_ffmpeg = True

    def _probe_first_frames(self, video_paths: dict[str, Path]) -> None:
        for key, capture in list(self._captures.items()):
            with SuppressNativeStderr():
                ok, frame = capture.read()
            if ok and frame is not None:
                capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
                self._positions[key] = 0
                continue
            capture.release()
            del self._captures[key]
            self._open_ffmpeg_stream(key, video_paths[key])

    def read(self, key: str, frame_index: int) -> np.ndarray:
        if key in self._streams:
            return self._streams[key].read(frame_index)
        capture = self._captures[key]
        if self._positions[key] != frame_index:
            capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
            self._positions[key] = frame_index
        ok, frame = capture.read()
        if not ok or frame is None:
            raise ValueError(f"failed to decode {key} frame {frame_index}")
        self._positions[key] += 1
        return frame

    def close(self) -> None:
        for capture in self._captures.values():
            capture.release()
        for stream in self._streams.values():
            stream.close()
        self._captures.clear()
        self._streams.clear()
        self._positions.clear()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows = []
    for line in path.read_text().splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def format_lerobot_path(template: str, episode_index: int, chunks_size: int) -> Path:
    episode_chunk = episode_index // max(int(chunks_size), 1)
    return Path(template.format(episode_chunk=episode_chunk, episode_index=episode_index))


def load_parquet_rows(path: Path) -> dict[str, list[Any]]:
    try:
        import pyarrow.parquet as pq
    except Exception as exc:
        raise RuntimeError(
            "pyarrow is required to read LeRobot parquet files. Install it with "
            "`python -m pip install pyarrow`."
        ) from exc
    return pq.read_table(path).to_pydict()


def array_from_cell(value: Any) -> np.ndarray:
    if hasattr(value, "as_py"):
        value = value.as_py()
    return np.asarray(value, dtype=float).reshape(-1)


def discover_video_keys(info: dict[str, Any]) -> tuple[str, ...]:
    features = info.get("features", {})
    available = [key for key, value in features.items() if value.get("dtype") == "video"]
    ordered = [key for key in PREFERRED_VIDEO_KEYS if key in available]
    ordered.extend(key for key in available if key not in ordered)
    if not ordered:
        raise ValueError("dataset metadata does not define any video features")
    return tuple(ordered[:4])


def load_lerobot_episode(dataset_root: Path, episode_index: int) -> LeRobotEpisode:
    root = dataset_root.expanduser().resolve()
    info_path = root / "meta" / "info.json"
    if not info_path.is_file():
        raise FileNotFoundError(f"LeRobot metadata not found: {info_path}")
    info = json.loads(info_path.read_text())
    if info.get("codebase_version") != "v2.1":
        print(f"[LeRobot] warning: expected codebase_version v2.1, got {info.get('codebase_version')!r}")

    chunks_size = int(info.get("chunks_size", 1000) or 1000)
    data_rel = format_lerobot_path(info.get("data_path", "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet"), episode_index, chunks_size)
    parquet_path = root / data_rel
    if not parquet_path.is_file():
        raise FileNotFoundError(f"LeRobot episode parquet not found: {parquet_path}")

    video_keys = discover_video_keys(info)
    video_paths: dict[str, Path] = {}
    video_template = info.get("video_path", "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4")
    episode_chunk = episode_index // max(chunks_size, 1)
    for key in video_keys:
        rel = Path(video_template.format(episode_chunk=episode_chunk, episode_index=episode_index, video_key=key))
        path = root / rel
        if not path.is_file():
            raise FileNotFoundError(f"LeRobot video not found for {key}: {path}")
        video_paths[key] = path

    columns = load_parquet_rows(parquet_path)
    if "action" not in columns or "observation.state" not in columns:
        raise ValueError("LeRobot parquet must contain 'action' and 'observation.state' columns")
    frame_count = len(columns["action"])
    timestamps = columns.get("timestamp", [i / float(info.get("fps", 30) or 30) for i in range(frame_count)])
    frame_indices = columns.get("frame_index", list(range(frame_count)))
    episode_indices = columns.get("episode_index", [episode_index] * frame_count)

    frames: list[dict[str, Any]] = []
    for row in range(frame_count):
        frames.append(
            {
                "idx": int(frame_indices[row]),
                "timestamp": float(timestamps[row]),
                "episode_index": int(episode_indices[row]),
                "observation.state": array_from_cell(columns["observation.state"][row]),
                "action": array_from_cell(columns["action"][row]),
            }
        )

    task = ""
    for item in read_jsonl(root / "meta" / "episodes.jsonl"):
        if int(item.get("episode_index", -1)) == episode_index:
            tasks = item.get("tasks", [])
            task = tasks[0] if tasks else ""
            break
    if not task:
        task_index = int(columns.get("task_index", [0])[0]) if frame_count else 0
        for item in read_jsonl(root / "meta" / "tasks.jsonl"):
            if int(item.get("task_index", -1)) == task_index:
                task = str(item.get("task", ""))
                break

    return LeRobotEpisode(
        root=root,
        episode_index=episode_index,
        parquet_path=parquet_path,
        video_paths=video_paths,
        frames=frames,
        info=info,
        task=task,
        fps=float(info.get("fps", 30) or 30),
        video_keys=video_keys,
    )


def episode_statistics(episode: LeRobotEpisode) -> dict[str, Any]:
    timestamps = np.asarray([frame["timestamp"] for frame in episode.frames], dtype=float)
    valid_timing = timestamps.size > 1 and bool(np.all(np.diff(timestamps) > 0.0))
    deltas_ms = np.diff(timestamps) * 1000.0 if valid_timing else np.asarray([], dtype=float)
    if valid_timing:
        duration = float(timestamps[-1] - timestamps[0])
        recorded_hz = (len(episode.frames) - 1) / duration if duration > 0 else episode.fps
    else:
        duration = (len(episode.frames) - 1) / max(episode.fps, 1e-6)
        recorded_hz = episode.fps
    return {
        "metadata_hz": episode.fps,
        "valid_timing": valid_timing,
        "duration": duration,
        "recorded_hz": recorded_hz,
        "deltas_ms": deltas_ms,
    }


def print_episode_statistics(stats: dict[str, Any]) -> None:
    timing_label = "recorded timestamps" if stats["valid_timing"] else "metadata fallback"
    print(
        f"[LeRobot] duration={stats['duration']:.3f}s, "
        f"effective_fps={stats['recorded_hz']:.3f}, "
        f"metadata_fps={stats['metadata_hz']:.3f} ({timing_label})"
    )
    deltas_ms = stats["deltas_ms"]
    if deltas_ms.size:
        print(
            "[LeRobot] frame_interval_ms: "
            f"median={np.median(deltas_ms):.2f}, "
            f"p95={np.percentile(deltas_ms, 95):.2f}, "
            f"max={np.max(deltas_ms):.2f}"
        )


def validate_all_frames(episode: LeRobotEpisode) -> None:
    for index, frame in enumerate(episode.frames):
        action = np.asarray(frame["action"], dtype=float).reshape(-1)
        state = np.asarray(frame["observation.state"], dtype=float).reshape(-1)
        if action.size < 16:
            raise ValueError(f"frame {index} action has {action.size} values; expected at least 16")
        if state.size < 16:
            raise ValueError(f"frame {index} observation.state has {state.size} values; expected at least 16")

    reader = LeRobotVideoReader(episode.video_paths, episode.info)
    try:
        for index in range(len(episode.frames)):
            for key in episode.video_keys:
                reader.read(key, index)
    finally:
        reader.close()
    print(
        f"[Validate] OK: decoded {len(episode.frames)} frames / "
        f"{len(episode.frames) * len(episode.video_keys)} video images"
    )


def playback_interval(frames: list[dict[str, Any]], index: int, timing: str, fallback_hz: float) -> float:
    """Return the unscaled delay after ``index`` for recorded or fixed timing."""
    fallback = 1.0 / max(fallback_hz, 1e-6)
    if timing != "recorded" or index + 1 >= len(frames):
        return fallback
    current = float(frames[index]["timestamp"])
    following = float(frames[index + 1]["timestamp"])
    if following <= current:
        return fallback
    return following - current


def poll_console_action() -> str | None:
    """Read one line-based replay command without blocking the GUI loop."""
    if not sys.stdin.isatty():
        return None
    try:
        readable, _, _ = select.select([sys.stdin], [], [], 0.0)
    except (OSError, ValueError):
        return None
    if not readable:
        return None
    command = sys.stdin.readline().strip().lower()
    if command in {"start", "play", "resume", "r"}:
        return "resume"
    if command in {"pause", "stop"}:
        return "pause-only"
    if command in {"prev", "previous", "left", "a"}:
        return "left"
    if command in {"next", "right", "d", "n"}:
        return "right"
    if command in {"quit", "q", "exit"}:
        return "quit"
    if command:
        print("[Replay] unknown terminal command; use start, pause, prev, next, or quit")
    return None


def sim_gripper_to_mujoco(value: float) -> float:
    """Map recorded Dex1 stroke values from 0-5.5 to MuJoCo prismatic stroke."""
    ratio = (float(value) - DEX1_SIM_CLOSE) / (DEX1_SIM_OPEN - DEX1_SIM_CLOSE)
    ratio = float(np.clip(ratio, 0.0, 1.0))
    return DEX1_MUJOCO_CLOSE + (DEX1_MUJOCO_OPEN - DEX1_MUJOCO_CLOSE) * ratio


def expand_hand_values(hand: np.ndarray) -> np.ndarray:
    """Return four MuJoCo Dex1 values from one value per side, same as replay_mcap."""
    hand = np.asarray(hand, dtype=float).reshape(-1)
    if hand.size >= 4:
        return hand[:4]
    if hand.size >= 2:
        left = sim_gripper_to_mujoco(hand[0])
        right = sim_gripper_to_mujoco(hand[1])
        return np.asarray([left, left, right, right], dtype=float)
    raise ValueError(f"recorded hand values has {hand.size} values; need 2 or 4 Dex1 values")


def vector_to_robot_control(vector: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Map LeRobot vectors to replay q and Dex1 hand arrays.

    The converted 16-value datasets use 14 arm joints followed by one left and
    one right Dex1 gripper stroke. Each side is mapped to MuJoCo stroke and then
    duplicated to that side's two URDF gripper joints, matching replay_mcap.py.
    Legacy 18/22-value datasets with four recorded gripper joints are still accepted.
    """
    values = np.asarray(vector, dtype=float).reshape(-1)
    q = np.zeros(18, dtype=float)
    hand = np.zeros(4, dtype=float)
    if values.size >= 22:
        q[:] = values[:18]
        hand[:] = expand_hand_values(values[18:22])
    elif values.size >= 18:
        q[4:18] = values[:14]
        hand[:] = expand_hand_values(values[14:18])
    elif values.size >= 16:
        q[4:18] = values[:14]
        hand[:] = expand_hand_values(values[14:16])
    elif values.size >= 14:
        q[4:18] = values[:14]
    else:
        raise ValueError(f"control vector has {values.size} values; expected at least 14")
    return q, hand


def select_control(frame: dict[str, Any], mode: str) -> tuple[np.ndarray, np.ndarray]:
    key = "action" if mode == "action" else "observation.state"
    return vector_to_robot_control(frame[key])


def draw_label(frame: np.ndarray, text: str) -> np.ndarray:
    result = frame.copy()
    cv2.putText(result, text, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(result, text, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 0), 2, cv2.LINE_AA)
    return result


def _resize_to(image: np.ndarray, width: int, height: int) -> np.ndarray:
    if image.shape[1] == width and image.shape[0] == height:
        return image
    return cv2.resize(image, (int(width), int(height)), interpolation=cv2.INTER_LINEAR)


def render_frame(
    video_reader: LeRobotVideoReader,
    episode: LeRobotEpisode,
    index: int,
    total: int,
    paused: bool,
    scale: float,
    elapsed_seconds: float,
    duration_seconds: float,
    speed: float,
    mujoco_replay: Any | None = None,
) -> np.ndarray:
    images = [video_reader.read(key, index) for key in episode.video_keys]
    if len(images) == 1:
        images = images * 4
    elif len(images) == 2:
        images = [images[0], images[1], images[0], images[1]]
    elif len(images) == 3:
        images = [images[0], images[1], images[2], images[2]]
    else:
        images = images[:4]
    labels = [VIDEO_LABELS.get(key, key.rsplit(".", 1)[-1]) for key in episode.video_keys]
    labels = (labels + labels[-1:] * 4)[:4]
    status = "PAUSED" if paused else "PLAY"
    labeled = [draw_label(image, f"{label} | {status} | {index + 1}/{total}") for image, label in zip(images, labels)]
    top = np.hstack(labeled[:2])
    bottom = np.hstack(labeled[2:])
    if top.shape[1] != bottom.shape[1]:
        width = max(top.shape[1], bottom.shape[1])
        top = _resize_to(top, width, top.shape[0])
        bottom = _resize_to(bottom, width, bottom.shape[0])
    display = np.vstack((top, bottom))
    if mujoco_replay is not None and getattr(mujoco_replay, "renderer", None) is not None:
        robot = mujoco_replay.render_bgr(height=display.shape[0], width=display.shape[0])
        robot = draw_label(robot, "mujoco")
        display = np.hstack((display, robot))
    footer = (
        f"{episode.name} | {elapsed_seconds:.2f}/{duration_seconds:.2f}s | "
        f"speed={speed:.2f}x"
    )
    cv2.putText(display, footer, (12, display.shape[0] - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(display, footer, (12, display.shape[0] - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2, cv2.LINE_AA)
    if scale != 1.0:
        display = cv2.resize(display, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
    return display


def _resolve_urdf_mesh_paths(urdf_path: Path) -> Path:
    """Return a temp URDF with relative mesh paths rewritten for MuJoCo."""
    tree = ET.parse(urdf_path)
    root = tree.getroot()
    changed = False
    for mesh in root.findall(".//mesh"):
        filename = mesh.attrib.get("filename", "")
        if not filename or Path(filename).is_absolute():
            continue
        resolved = (urdf_path.parent / filename).resolve()
        if not resolved.exists():
            fallback = (urdf_path.parent / "meshes" / Path(filename).name).resolve()
            if fallback.exists():
                resolved = fallback
        mesh.set("filename", str(resolved))
        changed = True
    if not changed:
        return urdf_path
    out_dir = Path(tempfile.gettempdir()) / "r1a7_mujoco_replay"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{urdf_path.stem}_resolved.urdf"
    tree.write(out_path, encoding="unicode")
    return out_path


class R1A7MujocoReplay:
    """MuJoCo replay that can render offscreen into the camera window."""

    def __init__(self, model_path: str, head_pose_file: str = "", offscreen: bool = False) -> None:
        if offscreen and "mujoco" not in sys.modules:
            os.environ["MUJOCO_GL"] = "egl"
        try:
            import mujoco
        except Exception as exc:
            raise MujocoReplayError(
                "failed to import mujoco; install it with `python -m pip install mujoco`"
            ) from exc

        self._mujoco = mujoco
        urdf = Path(model_path).expanduser().resolve()
        if not urdf.is_file():
            raise MujocoReplayError(f"MuJoCo model not found: {urdf}")
        resolved_urdf = _resolve_urdf_mesh_paths(urdf)
        self.model = mujoco.MjModel.from_xml_path(str(resolved_urdf))
        self.data = mujoco.MjData(self.model)
        self._qpos_by_joint: dict[str, int] = {}
        self._lower_by_joint: dict[str, float] = {}
        self._upper_by_joint: dict[str, float] = {}
        all_joints = (*MUJOCO_BODY_JOINTS, *MUJOCO_ARM_JOINTS, *MUJOCO_HAND_JOINTS, *MUJOCO_HEAD_JOINTS)
        missing: list[str] = []
        for name in all_joints:
            joint_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
            if joint_id < 0:
                missing.append(name)
                continue
            self._qpos_by_joint[name] = int(self.model.jnt_qposadr[joint_id])
            limited = bool(self.model.jnt_limited[joint_id])
            self._lower_by_joint[name] = float(self.model.jnt_range[joint_id, 0]) if limited else -np.inf
            self._upper_by_joint[name] = float(self.model.jnt_range[joint_id, 1]) if limited else np.inf
        required_missing = [name for name in (*MUJOCO_ARM_JOINTS, *MUJOCO_HAND_JOINTS) if name in missing]
        if required_missing:
            raise MujocoReplayError(f"URDF missing replay joints: {required_missing}")

        self.head_pose = np.zeros(2, dtype=float)
        if head_pose_file:
            self.head_pose = self._load_head_pose(Path(head_pose_file).expanduser())
        self.viewer = None
        self.renderer = None
        self._camera = None
        self._closed = False
        if offscreen:
            render_w, render_h = 960, 960
            self.model.vis.global_.offwidth = max(int(self.model.vis.global_.offwidth), render_w)
            self.model.vis.global_.offheight = max(int(self.model.vis.global_.offheight), render_h)
            try:
                self.renderer = mujoco.Renderer(self.model, height=render_h, width=render_w)
            except Exception as exc:
                raise MujocoReplayError(
                    f"failed to create an offscreen MuJoCo renderer: {exc}"
                ) from exc
            cam = mujoco.MjvCamera()
            mujoco.mjv_defaultFreeCamera(self.model, cam)
            cam.azimuth = 180.0
            cam.elevation = -15.0
            self._camera = cam
            print(f"[MuJoCo] 已拼入相机窗口（无独立 MuJoCo 窗口）: {urdf}")
        else:
            try:
                import mujoco.viewer
            except Exception as exc:
                raise MujocoReplayError(
                    "failed to import mujoco.viewer; install it with `python -m pip install mujoco`"
                ) from exc
            self.viewer = mujoco.viewer.launch_passive(self.model, self.data)
            print(f"[MuJoCo] viewer started with model: {urdf}")
        self.command(np.zeros(18, dtype=float), np.full(4, 0.0245, dtype=float))

    def _load_head_pose(self, path: Path) -> np.ndarray:
        try:
            values = json.loads(path.read_text()) if path.suffix.lower() == ".json" else path.read_text().split()
            pose = np.asarray(values, dtype=float).reshape(-1)
        except Exception as exc:
            raise MujocoReplayError(f"failed to load head pose file {path}: {exc}") from exc
        if pose.size < 2:
            raise MujocoReplayError(f"head pose file must contain at least 2 values: {path}")
        return pose[:2]

    def _set_joint(self, name: str, value: float) -> None:
        qpos_id = self._qpos_by_joint.get(name)
        if qpos_id is None:
            return
        clipped = float(np.clip(value, self._lower_by_joint[name], self._upper_by_joint[name]))
        self.data.qpos[qpos_id] = clipped

    def command(self, q: np.ndarray, hand: np.ndarray) -> None:
        q = np.asarray(q, dtype=float).reshape(-1)
        hand = np.asarray(hand, dtype=float).reshape(-1)
        if q.size >= 18:
            self._set_joint("waist_yaw_joint", q[3] if q.size > 3 else 0.0)
            for name, value in zip(MUJOCO_ARM_JOINTS, q[4:18]):
                self._set_joint(name, float(value))
        if hand.size >= 4:
            for name, value in zip(MUJOCO_HAND_JOINTS, hand[:4]):
                self._set_joint(name, float(value))
        self._set_joint("head_pitch_joint", float(self.head_pose[0]))
        self._set_joint("head_yaw_joint", float(self.head_pose[1]))
        self._mujoco.mj_forward(self.model, self.data)
        self.sync()

    def render_bgr(self, height: int, width: int) -> np.ndarray:
        if self.renderer is None:
            raise MujocoReplayError("offscreen renderer is not available")
        self.renderer.update_scene(self.data, camera=self._camera)
        rgb = self.renderer.render()
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        return _resize_to(bgr, width, height)

    def sync(self) -> None:
        if self.viewer is not None and self.viewer.is_running():
            self.viewer.sync()

    def is_running(self) -> bool:
        if self.renderer is not None:
            return not self._closed
        return bool(self.viewer is not None and self.viewer.is_running())

    def close(self) -> None:
        self._closed = True
        if self.renderer is not None:
            try:
                self.renderer.close()
            except Exception:
                pass
            self.renderer = None
        if self.viewer is not None:
            try:
                self.viewer.close()
            except Exception:
                pass
            self.viewer = None
            print("[MuJoCo] viewer closed")


class R1A7RealReplay:
    """Direct R1 arm and Dex1 command publisher for an already-recorded trajectory."""

    def __init__(self, net: str, head_pose_file: str) -> None:
        from unitree_sdk2py.core.channel import ChannelPublisher
        from unitree_sdk2py.idl.default import unitree_go_msg_dds__MotorCmd_
        from unitree_sdk2py.idl.unitree_go.msg.dds_ import MotorCmds_

        from robot.config import (
            DEX1_REAL_CLOSE,
            DEX1_REAL_OPEN,
            DEX1_SIM_CLOSE,
            DEX1_SIM_OPEN,
            load_head_pose,
        )
        from robot.r1_a7_real import REAL_JOINTS, R1A7LowCmdConfig, R1A7LowCmdTeleop

        self._motor_cmd_type = unitree_go_msg_dds__MotorCmd_
        self._motor_cmds_type = MotorCmds_
        self._publisher_type = ChannelPublisher
        self._real_joints = REAL_JOINTS
        self._dex1_real_close = DEX1_REAL_CLOSE
        self._dex1_real_open = DEX1_REAL_OPEN
        self._dex1_sim_close = DEX1_SIM_CLOSE
        self._dex1_sim_open = DEX1_SIM_OPEN
        joint_indices = {name: index for index, (name, _, _, _) in enumerate(REAL_JOINTS)}
        config = R1A7LowCmdConfig(interface=net, enable_motion=True, max_joint_delta=0.04, control_dt=0.02)
        self.arm = R1A7LowCmdTeleop(config, joint_indices)
        self.arm.init_dds()
        self.arm.wait_for_lowstate()

        if head_pose_file:
            head_pose = load_head_pose(head_pose_file)
            with self.arm.lock:
                self.arm.target_q[joint_indices["head_pitch_joint"]] = float(head_pose[0])
                self.arm.target_q[joint_indices["head_yaw_joint"]] = float(head_pose[1])
            print(f"[Real replay] fixed head pose loaded from {head_pose_file}")
        else:
            print("[Real replay] no head pose file; holding the current head pose")
        self.arm.start()

        self.left_publisher = self._publisher_type("rt/dex1/left/cmd", MotorCmds_)
        self.right_publisher = self._publisher_type("rt/dex1/right/cmd", MotorCmds_)
        self.left_publisher.Init()
        self.right_publisher.Init()
        self.left_message = self._make_gripper_message()
        self.right_message = self._make_gripper_message()
        print("[Real replay] rt/lowcmd and rt/dex1/{left,right}/cmd publishers are active")

    def _make_gripper_message(self):
        message = self._motor_cmds_type()
        command = self._motor_cmd_type()
        command.dq = 0.0
        command.tau = 0.0
        command.kp = 5.0
        command.kd = 0.05
        message.cmds = [command]
        return message

    def _sim_to_real(self, value: float) -> float:
        ratio = (self._dex1_sim_open - float(value)) / (
            self._dex1_sim_open - self._dex1_sim_close
        )
        ratio = float(np.clip(ratio, 0.0, 1.0))
        return self._dex1_real_open + (
            self._dex1_real_close - self._dex1_real_open
        ) * ratio

    def command(self, q: np.ndarray, hand: np.ndarray) -> None:
        arms = q[4:18]
        with self.arm.lock:
            self.arm.target_q[:14] = arms
        self.left_message.cmds[0].q = self._sim_to_real(hand[0])
        self.right_message.cmds[0].q = self._sim_to_real(hand[2])
        self.left_publisher.Write(self.left_message)
        self.right_publisher.Write(self.right_message)

    def stop(self) -> None:
        self.arm.stop()


def discover_episode_indices(dataset_root: Path) -> list[int]:
    root = dataset_root.expanduser().resolve()
    rows = read_jsonl(root / "meta" / "episodes.jsonl")
    indices = sorted({int(row["episode_index"]) for row in rows if "episode_index" in row})
    if indices:
        return indices

    info_path = root / "meta" / "info.json"
    if info_path.is_file():
        info = json.loads(info_path.read_text())
        total_episodes = int(info.get("total_episodes", 0) or 0)
        if total_episodes > 0:
            return list(range(total_episodes))
    return []


def next_episode_index(indices: list[int], current: int, step: int, loop: bool) -> int | None:
    if not indices:
        return None
    if current in indices:
        position = indices.index(current)
    else:
        position = min(range(len(indices)), key=lambda index: abs(indices[index] - current))
    target = position + step
    if 0 <= target < len(indices):
        return indices[target]
    if loop:
        return indices[0] if step > 0 else indices[-1]
    return None


def episode_frame_bounds(episode: LeRobotEpisode, args: argparse.Namespace) -> tuple[int, int]:
    frames = episode.frames
    range_start = max(0, int(args.start_frame))
    end = len(frames) if args.end_frame < 0 else min(len(frames), int(args.end_frame) + 1)
    if range_start >= end:
        raise SystemExit(f"Selected frame range is empty for episode {episode.episode_index}")
    return range_start, end


def print_episode_header(episode: LeRobotEpisode, stats: dict[str, Any], args: argparse.Namespace) -> None:
    range_start, end = episode_frame_bounds(episode, args)
    fallback_hz = float(args.hz or stats["metadata_hz"])
    timing = args.timing
    if timing == "recorded" and not stats["valid_timing"]:
        timing = "fixed"
    print(f"[LeRobot] dataset={episode.root}")
    print(f"[LeRobot] parquet={episode.parquet_path}")
    print(f"[LeRobot] episode={episode.episode_index}, frames={len(episode.frames)}, task={episode.task!r}")
    print(f"[LeRobot] video_keys={list(episode.video_keys)}")
    print_episode_statistics(stats)
    print(
        f"[Replay] timing={timing}, fallback_hz={fallback_hz:.3f}, "
        f"speed={args.speed:.2f}x, frames={range_start}-{end - 1}"
    )


def replay(args: argparse.Namespace) -> None:
    dataset_root = Path(args.dataset_root)
    episode_indices = discover_episode_indices(dataset_root)
    current_episode_index = int(args.episode_index)
    if episode_indices and current_episode_index not in episode_indices:
        raise SystemExit(
            f"episode {current_episode_index} not found; available episodes: "
            f"{episode_indices[0]}-{episode_indices[-1]}"
        )

    first_episode = load_lerobot_episode(dataset_root, current_episode_index)
    first_stats = episode_statistics(first_episode)
    print_episode_header(first_episode, first_stats, args)

    if args.validate_only:
        validate_all_frames(first_episode)
        return

    preview = None
    if not args.no_video:
        try:
            preview = ReplayPreview(args.preview_backend)
        except PreviewError as exc:
            raise SystemExit(f"[Replay] preview unavailable: {exc}") from exc

    real = None
    if args.no_robot and args.motion_mode:
        print("[Replay] --no-robot overrides --motion-mode; no robot commands will be sent.")
    if args.motion_mode and not args.no_robot:
        if args.confirm != "REPLAY_R1":
            raise SystemExit("Real replay is blocked. Re-run with --motion-mode --confirm REPLAY_R1 after securing the robot.")
        real = R1A7RealReplay(args.net, args.head_pose_file)

    mujoco_replay = None
    if args.mujoco:
        try:
            mujoco_replay = R1A7MujocoReplay(
                args.mujoco_model,
                args.head_pose_file,
                offscreen=preview is not None,
            )
        except MujocoReplayError as exc:
            raise SystemExit(f"[MuJoCo] unavailable: {exc}") from exc

    paused = bool(args.start_paused)
    if preview is not None and mujoco_replay is not None and mujoco_replay.renderer is not None:
        print("[Replay] 单窗口：左四路相机，右 MuJoCo")
    print("[Replay] q: quit, space: pause, left/right or a/d or p/n: previous/next episode")
    if paused:
        print(
            "[Replay] START PAUSED: confirm the four-camera preview, then either "
            "press Space/Enter in the preview window or type 'start' in this terminal"
        )
    print("[Replay] terminal controls: start, pause, prev, next, quit (press Enter after the command)")

    def play_start_delay(
        episode: LeRobotEpisode,
        video_reader: LeRobotVideoReader | None,
        range_start: int,
        selected_duration: float,
    ) -> str | None:
        start_delay = max(0.0, float(args.start_delay))
        if start_delay <= 0.0:
            return None
        print(
            f"[Replay] AUTO START in {start_delay:.1f}s; showing the first "
            "four-camera frame before motion"
        )
        delay_deadline = time.monotonic() + start_delay
        last_second = None
        while True:
            remaining_delay = delay_deadline - time.monotonic()
            if remaining_delay <= 0.0:
                break
            second = max(1, int(np.ceil(remaining_delay)))
            if second != last_second:
                print(f"[Replay] starting in {second}...")
                last_second = second
            if mujoco_replay is not None:
                q, hand = select_control(episode.frames[range_start], args.mode)
                mujoco_replay.command(q, hand)
                if not mujoco_replay.is_running():
                    return "quit"
            if preview is not None and video_reader is not None:
                display = render_frame(
                    video_reader,
                    episode,
                    range_start,
                    len(episode.frames),
                    True,
                    args.preview_scale,
                    0.0,
                    selected_duration,
                    args.speed,
                    mujoco_replay=mujoco_replay,
                )
                action = preview.show(display)
                if action in {"quit", "left", "right"}:
                    return action
            console_action = poll_console_action()
            if console_action in {"quit", "left", "right"}:
                return console_action
            time.sleep(0.02)
        print("[Replay] AUTO START")
        return None

    video_reader: LeRobotVideoReader | None = None
    try:
        episode = first_episode
        stats = first_stats
        first_loaded = True
        while True:
            if not first_loaded:
                episode = load_lerobot_episode(dataset_root, current_episode_index)
                stats = episode_statistics(episode)
                print_episode_header(episode, stats, args)
            first_loaded = False

            if video_reader is not None:
                video_reader.close()
            video_reader = None if args.no_video else LeRobotVideoReader(episode.video_paths, episode.info)

            frames = episode.frames
            range_start, end = episode_frame_bounds(episode, args)
            index = range_start
            fallback_hz = float(args.hz or stats["metadata_hz"])
            timing = args.timing
            if timing == "recorded" and not stats["valid_timing"]:
                print("[Replay] recorded timestamps are unavailable; falling back to fixed timing")
                timing = "fixed"
            first_timestamp = float(frames[range_start]["timestamp"])
            final_timestamp = float(frames[end - 1]["timestamp"])
            selected_duration = final_timestamp - first_timestamp if final_timestamp >= first_timestamp else (end - range_start - 1) / fallback_hz

            delayed_action = play_start_delay(episode, video_reader, range_start, selected_duration)
            if delayed_action == "quit":
                print("[Replay] cancelled before motion")
                break
            if delayed_action in {"left", "right"}:
                step = -1 if delayed_action == "left" else 1
                target = next_episode_index(episode_indices, current_episode_index, step, args.loop)
                if target is None:
                    print("[Replay] no more episode")
                    continue
                current_episode_index = target
                continue

            next_deadline = time.monotonic()
            switch_to_episode: int | None = None
            while True:
                console_action = poll_console_action()
                if console_action == "quit":
                    print("[Replay] QUIT requested from terminal")
                    return
                if console_action in {"left", "right"}:
                    step = -1 if console_action == "left" else 1
                    target = next_episode_index(episode_indices, current_episode_index, step, args.loop)
                    if target is None:
                        print("[Replay] no more episode")
                        paused = True
                        continue
                    switch_to_episode = target
                    break
                if console_action == "resume" and paused:
                    paused = False
                    next_deadline = time.monotonic()
                    print("[Replay] RESUMED from terminal")
                elif console_action == "pause-only" and not paused:
                    paused = True
                    print("[Replay] PAUSED from terminal")

                frame = frames[index]
                q = None
                hand = None
                if real is not None or mujoco_replay is not None:
                    q, hand = select_control(frame, args.mode)
                if real is not None and not paused:
                    assert q is not None and hand is not None
                    real.command(q, hand)
                if mujoco_replay is not None:
                    assert q is not None and hand is not None
                    mujoco_replay.command(q, hand)
                    if not mujoco_replay.is_running():
                        print("[Replay] MuJoCo window closed")
                        return

                action = None
                if preview is not None and video_reader is not None:
                    display = render_frame(
                        video_reader,
                        episode,
                        index,
                        len(frames),
                        paused,
                        args.preview_scale,
                        float(frame["timestamp"]) - first_timestamp,
                        selected_duration,
                        args.speed,
                        mujoco_replay=mujoco_replay,
                    )
                    action = preview.show(display)
                if action == "quit":
                    return
                if action == "pause":
                    paused = not paused
                    if not paused:
                        next_deadline = time.monotonic()
                        print("[Replay] RESUMED from preview window")
                    else:
                        print("[Replay] PAUSED from preview window")
                    continue
                if action in {"left", "right"}:
                    step = -1 if action == "left" else 1
                    target = next_episode_index(episode_indices, current_episode_index, step, args.loop)
                    if target is None:
                        print("[Replay] no more episode")
                        paused = True
                        continue
                    switch_to_episode = target
                    break
                if paused:
                    time.sleep(0.01)
                    continue

                interval = playback_interval(frames, index, timing, fallback_hz) / args.speed
                index += 1
                if index >= end:
                    target = next_episode_index(episode_indices, current_episode_index, 1, args.loop)
                    if target is None:
                        print("[Replay] finished")
                        return
                    switch_to_episode = target
                    print(f"[Replay] next episode: {switch_to_episode}")
                    break
                next_deadline += interval
                remaining = next_deadline - time.monotonic()
                if remaining > 0:
                    time.sleep(remaining)

            if switch_to_episode is not None:
                current_episode_index = switch_to_episode
                continue
    finally:
        if video_reader is not None:
            video_reader.close()
        if preview is not None:
            preview.close()
        if real is not None:
            real.stop()
            print("[Real replay] arm lowcmd publisher stopped")
        if not args.loop and mujoco_replay is not None and mujoco_replay.viewer is not None:
            print("[MuJoCo] viewer process exiting")
            sys.stdout.flush()
            sys.stderr.flush()
            os._exit(0)
        if mujoco_replay is not None:
            mujoco_replay.close()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--dataset-root",
        "--episode",
        dest="dataset_root",
        default=str(DEFAULT_DATASET_ROOT),
        help="Path to a LeRobot v2.1 dataset root such as data/task_1",
    )
    parser.add_argument(
        "--episode-index",
        type=int,
        default=0,
        help="LeRobot episode index to replay (default: 0)",
    )
    parser.add_argument("--mode", choices=["action", "state"], default="action")
    parser.add_argument(
        "--timing",
        choices=["recorded", "fixed"],
        default="recorded",
        help="Use per-frame timestamps (default) or a fixed --hz",
    )
    parser.add_argument(
        "--hz",
        type=float,
        default=None,
        help="Fixed/fallback sample frequency (default: LeRobot metadata fps)",
    )
    parser.add_argument("--speed", type=float, default=1.0, help="Playback speed multiplier")
    parser.add_argument("--loop", action="store_true")
    parser.add_argument(
        "--start-paused",
        action="store_true",
        help="Show the first frame and wait for Space before playback starts",
    )
    parser.add_argument(
        "--start-delay",
        type=float,
        default=0.0,
        help="Show the first camera frame for N seconds before automatic playback",
    )
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument("--end-frame", type=int, default=-1, help="Inclusive final frame; -1 means final episode frame")
    parser.add_argument("--no-video", action="store_true", help="Validate/play commands without a preview window")
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Decode and validate all videos plus action/state arrays, print statistics, then exit",
    )
    parser.add_argument(
        "--preview-backend",
        choices=["auto", "opencv", "matplotlib"],
        default="auto",
        help="Preview GUI backend; auto falls back to Matplotlib when OpenCV is headless",
    )
    parser.add_argument("--preview-scale", type=float, default=0.75)
    parser.add_argument(
        "--mujoco",
        action="store_true",
        help="Replay recorded joints; with camera preview, composite into one window",
    )
    parser.add_argument(
        "--mujoco-model",
        default=str(DEFAULT_MUJOCO_MODEL),
        help="URDF/XML model used by --mujoco (default: assets/r1_a7/A7.urdf)",
    )
    parser.add_argument("--motion-mode", action="store_true", help="Enable real R1 arm and Dex1 command publishing")
    parser.add_argument(
        "--no-robot",
        "--no_robot",
        dest="no_robot",
        action="store_true",
        help="Disable all real-robot DDS and command publishing",
    )
    parser.add_argument("--confirm", default="", help="Must be exactly REPLAY_R1 when using --motion-mode")
    parser.add_argument("--net", default="enp49s0", help="Local DDS network interface for real replay")
    parser.add_argument(
        "--head-pose-file",
        default="",
        help="Fixed R1 head target used during real and MuJoCo replay",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.speed <= 0.0:
        raise SystemExit("--speed must be > 0")
    if args.hz is not None and args.hz <= 0.0:
        raise SystemExit("--hz must be > 0")
    if args.preview_scale <= 0.0:
        raise SystemExit("--preview-scale must be > 0")
    if args.start_delay < 0.0:
        raise SystemExit("--start-delay must be >= 0")
    if args.validate_only and args.mujoco:
        raise SystemExit("--validate-only cannot be combined with --mujoco")
    replay(args)


if __name__ == "__main__":
    main()
