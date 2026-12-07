#!/usr/bin/env python3
"""Replay and inspect G1 whole-body MCAP episodes.

The expected MCAP contains JSON messages on:

    /episode/meta
    /whole_body/frame

Each frame stores a stitched JPEG in ``colors.color_0`` (typically 2560x480:
    head L/R + wrist L/R), a 36-D ``states.robot_q_current`` vector:

    xyz + root quaternion wxyz + 29 G1 joints

and an 82-D SMPL action in ``actions.frame_pos`` (or legacy ``actions.frame``):

    24 joint xyz + root quaternion wxyz + 6 wrist values

MuJoCo preview shows both the G1 29-DoF state and the SMPL skeleton. Skeleton
drawing follows ``wbc_505_smpl_885_cpp/src/display.cpp``.

Default mode is visual-only. This script does not publish real-robot commands.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import select
import struct
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, BinaryIO, Iterator

import cv2
import numpy as np
from mcap.reader import make_reader
from mcap.records import Channel, DataEnd, Message
from mcap.stream_reader import StreamReader

SCRIPT_PATH = Path(__file__).resolve()
PROJECT_ROOT = SCRIPT_PATH.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DEFAULT_EPISODE = PROJECT_ROOT / "data" / "episode_0000.mcap"
DEFAULT_MUJOCO_MODEL = PROJECT_ROOT / "assets" / "g1" / "g1_mocap_29dof.xml"
DEFAULT_BRAINCO_MUJOCO_MODEL = (
    PROJECT_ROOT / "assets" / "g1" / "g1_brainco" / "g1_29dof_brainco_hand_abs.urdf"
)
PREVIEW_WINDOW = "G1 MCAP replay: cameras + mujoco"
# Brainco DDS / MCAP hand_cmd is raw 6D per hand (no Psi0 2D→6D broadcast):
# [thumb_metacarpal, thumb_proximal(aux), index, middle, ring, pinky].
BRAINCO_HAND_JOINTS = (
    (
        "left_thumb_metacarpal_joint",
        "left_thumb_proximal_joint",
        "left_index_proximal_joint",
        "left_middle_proximal_joint",
        "left_ring_proximal_joint",
        "left_pinky_proximal_joint",
    ),
    (
        "right_thumb_metacarpal_joint",
        "right_thumb_proximal_joint",
        "right_index_proximal_joint",
        "right_middle_proximal_joint",
        "right_ring_proximal_joint",
        "right_pinky_proximal_joint",
    ),
)
BRAINCO_DISTAL_FROM_PROXIMAL = {
    "left_thumb_proximal_joint": ("left_thumb_distal_joint", 1.0),
    "left_index_proximal_joint": ("left_index_distal_joint", 1.155),
    "left_middle_proximal_joint": ("left_middle_distal_joint", 1.155),
    "left_ring_proximal_joint": ("left_ring_distal_joint", 1.155),
    "left_pinky_proximal_joint": ("left_pinky_distal_joint", 1.155),
    "right_thumb_proximal_joint": ("right_thumb_distal_joint", 1.0),
    "right_index_proximal_joint": ("right_index_distal_joint", 1.155),
    "right_middle_proximal_joint": ("right_middle_distal_joint", 1.155),
    "right_ring_proximal_joint": ("right_ring_distal_joint", 1.155),
    "right_pinky_proximal_joint": ("right_pinky_distal_joint", 1.155),
}

CAMERA_STRIP_KEY = "color_0"
CAMERA_LABELS = (
    "head_left",
    "head_right",
    "wrist_left",
    "wrist_right",
)
G1_QPOS_SIZE = 36
G1_JOINT_COUNT = 29
G1_HINGE_JOINTS = (
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
    "waist_yaw_joint",
    "waist_roll_joint",
    "waist_pitch_joint",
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
SMPL_ACTION_SIZE = 82
SMPL_JOINT_COUNT = 24
SMPL_PARENTS = (-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19, 20, 21)
SMPL_BONES = (
    (0, 1), (1, 4), (4, 7), (7, 10),
    (0, 2), (2, 5), (5, 8), (8, 11),
    (0, 3), (3, 6), (6, 9), (9, 12), (12, 15),
    (12, 13), (13, 16), (16, 18), (18, 20), (20, 22),
    (12, 14), (14, 17), (17, 19), (19, 21), (21, 23),
)
SMPL_LEFT = frozenset({1, 4, 7, 10, 13, 16, 18, 20, 22})
SMPL_RIGHT = frozenset({2, 5, 8, 11, 14, 17, 19, 21, 23})
SMPL_REST_YUP = np.array(
    [
        [0.0, 0.0, 0.0],
        [0.074741, -0.093560, -0.003486],
        [-0.074741, -0.093560, -0.003486],
        [0.0, 0.112003, -0.031303],
        [0.109339, -0.477648, -0.014084],
        [-0.109339, -0.477648, -0.014084],
        [0.0, 0.245255, -0.032571],
        [0.094756, -0.885206, -0.060656],
        [-0.094756, -0.885206, -0.060656],
        [0.0, 0.299528, -0.001681],
        [0.122099, -0.938555, 0.063346],
        [-0.122099, -0.938555, 0.063346],
        [0.0, 0.523536, -0.056669],
        [0.087723, 0.427340, -0.043115],
        [-0.087723, 0.427340, -0.043115],
        [0.0, 0.584206, -0.005528],
        [0.187642, 0.462535, -0.054506],
        [-0.187642, 0.462535, -0.054506],
        [0.453092, 0.449081, -0.081596],
        [-0.453092, 0.449081, -0.081596],
        [0.711685, 0.458878, -0.082685],
        [-0.711685, 0.458878, -0.082685],
        [0.798903, 0.451279, -0.095703],
        [-0.798903, 0.451279, -0.095703],
    ],
    dtype=float,
)


class PreviewError(RuntimeError):
    """Raised when the requested replay preview cannot be initialized."""


class MujocoReplayError(RuntimeError):
    """Raised when the MuJoCo replay model cannot be initialized."""


def opencv_gui_available() -> bool:
    """Return whether this OpenCV build has a HighGUI backend."""
    for line in cv2.getBuildInformation().splitlines():
        if line.strip().startswith("GUI:"):
            return line.split(":", 1)[1].strip().upper() != "NONE"
    return False


class ReplayPreview:
    """Display replay frames through OpenCV or a Matplotlib fallback."""

    def __init__(self, requested_backend: str, *, quiet: bool = False) -> None:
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
        if not quiet:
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

    def show(self, bgr: np.ndarray | None, wait_ms: int = 1) -> str | None:
        """Show one BGR frame (or keep the last) and return a keyboard action."""
        if self.backend == "opencv":
            try:
                if bgr is not None:
                    cv2.imshow(PREVIEW_WINDOW, bgr)
                key = cv2.waitKeyEx(max(1, int(wait_ms)))
            except cv2.error as exc:
                raise PreviewError(f"OpenCV preview failed: {exc}") from exc
            return self._opencv_action_for_key(key)

        assert self.plt is not None
        try:
            if bgr is not None:
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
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
            self.plt.pause(max(0.001, float(wait_ms) / 1000.0))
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
                # Give Qt/OpenCV a few event-loop ticks to process close events.
                for _ in range(5):
                    cv2.waitKey(1)
            except cv2.error:
                pass
        elif self.plt is not None and self.figure is not None:
            self.plt.close(self.figure)


def decode_image(record: dict[str, Any]) -> np.ndarray:
    if not isinstance(record, dict) or record.get("encoding") != "jpeg":
        raise ValueError("camera record is not a JPEG object")
    encoded = record.get("data")
    if not isinstance(encoded, str):
        raise ValueError("camera JPEG data is missing")
    cache = getattr(decode_image, "_cache", None)
    if cache is not None and cache[0] is encoded:
        return cache[1]
    frame = cv2.imdecode(np.frombuffer(base64.b64decode(encoded), dtype=np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError("failed to decode camera JPEG")
    decode_image._cache = (encoded, frame)  # type: ignore[attr-defined]
    return frame


def episode_messages(stream: BinaryIO) -> Iterator[tuple[str, Message]]:
    # An older 82D-to-72D writer emitted an unindexed 16-byte Footer without its CRC.
    short_footer = struct.pack("<BQQQ", 2, 16, 0, 0) + b"\x89MCAP0\r\n"
    if stream.seek(0, os.SEEK_END) >= len(short_footer):
        stream.seek(-len(short_footer), os.SEEK_END)
        legacy_footer = stream.read() == short_footer
    else:
        legacy_footer = False
    stream.seek(0)
    topics = ("/episode/meta", "/whole_body/frame")
    if not legacy_footer:
        for _, channel, message in make_reader(stream).iter_messages(topics=topics):
            yield channel.topic, message
        return

    channels: dict[int, str] = {}
    for record in StreamReader(stream).records:
        if isinstance(record, DataEnd):
            break
        if isinstance(record, Channel):
            channels[record.id] = record.topic
        if isinstance(record, Message) and channels[record.channel_id] in topics:
            yield channels[record.channel_id], record


def load_episode(
    path: Path, *, include_images: bool = True
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"MCAP file not found: {path}")

    frames: list[dict[str, Any]] = []
    info: dict[str, Any] = {}
    text: dict[str, Any] = {}
    with path.open("rb") as stream:
        for topic, message in episode_messages(stream):
            try:
                payload = json.loads(message.data.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise ValueError(f"invalid JSON on topic {topic}: {exc}") from exc
            if topic == "/episode/meta":
                maybe_info = payload.get("info")
                if isinstance(maybe_info, dict) and maybe_info:
                    info = maybe_info
                maybe_text = payload.get("text")
                if isinstance(maybe_text, dict) and maybe_text:
                    text = maybe_text
            else:
                if not include_images:
                    payload.pop("colors", None)
                    payload.pop("depths", None)
                frames.append(payload)
    if not frames:
        raise ValueError("MCAP contains no /whole_body/frame messages")
    frames.sort(key=lambda frame: int(frame.get("idx", 0)))
    return frames, info, text


def split_camera_strip(image: np.ndarray, labels: tuple[str, ...] = CAMERA_LABELS) -> list[np.ndarray]:
    """Split a horizontally concatenated camera JPEG into per-view tiles."""
    tiles = max(1, len(labels))
    height, width = image.shape[:2]
    if width < tiles:
        return [image] * tiles
    tile_w = width // tiles
    views = [image[:, index * tile_w : (index + 1) * tile_w] for index in range(tiles)]
    remainder = width - tile_w * tiles
    if remainder:
        views[-1] = image[:, (tiles - 1) * tile_w :]
    return views


def camera_images(frame: dict[str, Any]) -> list[np.ndarray]:
    colors = frame.get("colors", {})
    if CAMERA_STRIP_KEY not in colors:
        raise ValueError(f"frame is missing required camera '{CAMERA_STRIP_KEY}'")
    return split_camera_strip(decode_image(colors[CAMERA_STRIP_KEY]))


def validate_episode(
    frames: list[dict[str, Any]], info: dict[str, Any], *, require_camera: bool = True
) -> None:
    colors = frames[0].get("colors", {})
    if CAMERA_STRIP_KEY not in colors and require_camera:
        raise ValueError(f"first frame is missing required camera '{CAMERA_STRIP_KEY}'")
    if CAMERA_STRIP_KEY in colors:
        image = decode_image(colors[CAMERA_STRIP_KEY])
        if image.shape[1] < len(CAMERA_LABELS):
            raise ValueError(f"{CAMERA_STRIP_KEY} is too narrow to split into {len(CAMERA_LABELS)} views: {image.shape}")
    q = np.asarray(frames[0].get("states", {}).get("robot_q_current", []), dtype=float).reshape(-1)
    if q.size < G1_QPOS_SIZE:
        raise ValueError(f"states.robot_q_current has {q.size} values; expected {G1_QPOS_SIZE}")


def frame_timestamp_ns(frame: dict[str, Any]) -> int | None:
    """Return a positive sample timestamp, or ``None`` for legacy frames."""
    try:
        timestamp = int(frame.get("sample_time_ns", 0))
    except (TypeError, ValueError):
        return None
    return timestamp if timestamp > 0 else None


def episode_statistics(
    frames: list[dict[str, Any]], info: dict[str, Any]
) -> dict[str, Any]:
    """Summarize timing and repeated source/image frames without decoding JPEGs."""
    metadata_hz = float(info.get("record_fps") or info.get("frequency_hz") or 30.0)
    timestamps = [frame_timestamp_ns(frame) for frame in frames]
    valid_timing = all(timestamp is not None for timestamp in timestamps)
    deltas_ms = np.asarray([], dtype=float)
    duration = 0.0
    recorded_hz = metadata_hz
    if valid_timing and len(timestamps) > 1:
        values = np.asarray(timestamps, dtype=np.int64)
        deltas = np.diff(values).astype(float) / 1e9
        valid_timing = bool(np.all(deltas > 0.0))
        if valid_timing:
            duration = float((values[-1] - values[0]) / 1e9)
            recorded_hz = (len(frames) - 1) / duration if duration > 0.0 else metadata_hz
            deltas_ms = deltas * 1000.0
    if not valid_timing:
        duration = (len(frames) - 1) / max(metadata_hz, 1e-6)

    source_ids = [frame.get("image_source_frame_id") for frame in frames]
    source_ids_available = all(value is not None for value in source_ids)
    source_repeats = 0
    unique_sources = 0
    if source_ids_available:
        normalized_ids = [int(value) for value in source_ids]
        source_repeats = sum(
            current == previous
            for previous, current in zip(normalized_ids, normalized_ids[1:])
        )
        unique_sources = len(set(normalized_ids))

    camera_repeats: dict[str, tuple[int, int]] = {}
    previous_data: str | None = None
    repeated_transitions = 0
    current_run = 0
    longest_run = 0
    for frame in frames:
        record = frame.get("colors", {}).get(CAMERA_STRIP_KEY, {})
        data = record.get("data") if isinstance(record, dict) else None
        if not isinstance(data, str):
            current_run = 0
            previous_data = None
            continue
        if data == previous_data:
            repeated_transitions += 1
            current_run += 1
        else:
            current_run = 1
        longest_run = max(longest_run, current_run)
        previous_data = data
    camera_repeats[CAMERA_STRIP_KEY] = (repeated_transitions, longest_run)

    return {
        "metadata_hz": metadata_hz,
        "valid_timing": valid_timing,
        "duration": duration,
        "recorded_hz": recorded_hz,
        "deltas_ms": deltas_ms,
        "source_ids_available": source_ids_available,
        "source_repeats": source_repeats,
        "unique_sources": unique_sources,
        "camera_repeats": camera_repeats,
    }


def print_episode_statistics(frames: list[dict[str, Any]], stats: dict[str, Any]) -> None:
    timing_label = "recorded timestamps" if stats["valid_timing"] else "metadata fallback"
    print(
        f"[MCAP] duration={stats['duration']:.3f}s, "
        f"effective_fps={stats['recorded_hz']:.3f}, "
        f"metadata_fps={stats['metadata_hz']:.3f} ({timing_label})"
    )
    deltas_ms = stats["deltas_ms"]
    if deltas_ms.size:
        print(
            "[MCAP] frame_interval_ms: "
            f"median={np.median(deltas_ms):.2f}, "
            f"p95={np.percentile(deltas_ms, 95):.2f}, "
            f"max={np.max(deltas_ms):.2f}"
        )
    if stats["source_ids_available"]:
        print(
            f"[MCAP] image_source_frames={stats['unique_sources']}/{len(frames)}, "
            f"repeated_transitions={stats['source_repeats']}"
        )
    repeat_summary = ", ".join(
        f"{label}={repeats} (longest_run={longest})"
        for label, (repeats, longest) in stats["camera_repeats"].items()
    )
    print(f"[MCAP] identical_image_transitions: {repeat_summary}")


def validate_all_frames(frames: list[dict[str, Any]]) -> None:
    """Decode every camera frame and report the frame index on corruption."""
    for index, frame in enumerate(frames):
        colors = frame.get("colors", {})
        if CAMERA_STRIP_KEY not in colors:
            raise ValueError(f"frame {index} is missing required camera '{CAMERA_STRIP_KEY}'")
        try:
            decode_image(colors[CAMERA_STRIP_KEY])
        except Exception as exc:
            raise ValueError(f"frame {index}, camera {CAMERA_STRIP_KEY}: {exc}") from exc
    print(f"[Validate] OK: decoded {len(frames)} frames / {CAMERA_STRIP_KEY}")


def playback_interval(
    frames: list[dict[str, Any]], index: int, timing: str, fallback_hz: float
) -> float:
    """Return the unscaled delay after ``index`` for recorded or fixed timing."""
    fallback = 1.0 / max(fallback_hz, 1e-6)
    if timing != "recorded" or index + 1 >= len(frames):
        return fallback
    current = frame_timestamp_ns(frames[index])
    following = frame_timestamp_ns(frames[index + 1])
    if current is None or following is None or following <= current:
        return fallback
    return (following - current) / 1e9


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


def select_control(frame: dict[str, Any], mode: str) -> tuple[np.ndarray, np.ndarray]:
    states = frame.get("states", {})
    actions = frame.get("actions", {})
    if mode == "action" and "robot_q_desired" in actions:
        q = np.asarray(actions.get("robot_q_desired", []), dtype=float).reshape(-1)
        hand = np.asarray(actions.get("hand_cmd", []), dtype=float).reshape(-1)
    else:
        q = np.asarray(states.get("robot_q_current", []), dtype=float).reshape(-1)
        hand = np.asarray(
            actions.get("hand_cmd", []) if mode == "action" else states.get("hand_state", []),
            dtype=float,
        ).reshape(-1)
    if q.size < G1_QPOS_SIZE:
        raise ValueError(
            f"G1 robot qpos has {q.size} values; expected {G1_QPOS_SIZE} "
            "(xyz + quat wxyz + 29 dof)"
        )
    return q[:G1_QPOS_SIZE], hand


def _as_finite_vector(value: Any) -> np.ndarray:
    array = np.asarray(value, dtype=float).reshape(-1)
    if array.size == 0 or not np.all(np.isfinite(array)):
        return np.asarray([], dtype=float)
    return array


def select_smpl_axis(frame: dict[str, Any]) -> np.ndarray:
    actions = frame.get("actions", frame)
    if isinstance(actions, dict):
        return _as_finite_vector(actions.get("frame_axis", actions.get("frame", [])))
    return np.empty(0)


def select_smpl_overlay(frame: dict[str, Any], robot_q: np.ndarray) -> tuple[np.ndarray, bool, str] | None:
    """Return (pose76+, world_smpl, source) matching wbc_505_smpl_885_cpp replay."""
    actions = frame.get("actions", {}) if isinstance(frame.get("actions"), dict) else {}
    axis = select_smpl_axis(frame)
    if axis.size == 72:
        root = np.asarray(robot_q[:3], dtype=float)
        root_xyz = _as_finite_vector(actions.get("root_xyz", []))
        if root_xyz.size >= 3:
            root = root_xyz[:3]
        return smpl72_fk_world_pose(axis, root), True, "frame_axis"
    for key in ("frame_pos", "frame"):
        pose = _as_finite_vector(actions.get(key, []))
        if pose.size >= 76:
            out = np.zeros(SMPL_ACTION_SIZE, dtype=float)
            out[: min(pose.size, SMPL_ACTION_SIZE)] = pose[: min(pose.size, SMPL_ACTION_SIZE)]
            if float(np.linalg.norm(out[72:76])) < 1e-9:
                out[72] = 1.0
            return out, False, key
    return None


def command_mujoco_frame(mujoco_replay: Any, frame: dict[str, Any], mode: str) -> None:
    q, hand = select_control(frame, mode)
    overlay = select_smpl_overlay(frame, q)
    if overlay is None:
        mujoco_replay.command(q, hand)
        return
    pose, world, source = overlay
    mujoco_replay.command(q, hand, pose, world, source)


def smpl_offset_xy_from_robot(robot_q: np.ndarray) -> tuple[float, float]:
    """Same left-side skeleton offset used by the 885 MuJoCo overlay."""
    q = np.asarray(robot_q, dtype=float).reshape(-1)
    robot_R = _quat_wxyz_to_mat3(q[3:7] if q.size >= 7 else np.array([1.0, 0.0, 0.0, 0.0]))
    return (0.55 * float(robot_R[0, 1]), 0.55 * float(robot_R[1, 1]))


def place_sonic_smpl_joints(
    joints_local: np.ndarray,
    robot_q: np.ndarray,
    *,
    offset_xy: tuple[float, float] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Place SONIC root-local joints with the same standing layout as 885.

    Matches ``G1MujocoReplay.command`` + ``smpl_pose_to_world_joints(..., world_smpl=True)``:
    rotate into world, then force pelvis xy onto ``robot_xy + left_offset``, then ground feet.
    """
    joints = np.asarray(joints_local, dtype=float).reshape(SMPL_JOINT_COUNT, 3).copy()
    q = np.asarray(robot_q, dtype=float).reshape(-1)
    root = q[:3]
    rotation = _quat_wxyz_to_mat3(q[3:7] if q.size >= 7 else np.array([1.0, 0.0, 0.0, 0.0]))
    world = (rotation @ joints.T).T + root
    if offset_xy is None:
        offset_xy = smpl_offset_xy_from_robot(q)
    anchor = (float(root[0]) + float(offset_xy[0]), float(root[1]) + float(offset_xy[1]))
    pelvis = world[0].copy()
    world[:, 0] += anchor[0] - float(pelvis[0])
    world[:, 1] += anchor[1] - float(pelvis[1])
    foot_ids = np.array([7, 8, 10, 11])
    foot_z = world[foot_ids, 2]
    finite = foot_z[np.isfinite(foot_z)]
    if finite.size:
        world[:, 2] += 0.02 - float(np.min(finite))
    return world, rotation


def command_sonic_mujoco(
    mujoco_replay: Any,
    robot_q: np.ndarray,
    hand: np.ndarray,
    smpl_joints: np.ndarray | None = None,
) -> None:
    """Drive MuJoCo with SONIC ``robot_qpos`` and optional SONIC SMPL joints."""
    if smpl_joints is None or not np.any(np.isfinite(smpl_joints)):
        mujoco_replay.command(robot_q, hand)
        return
    mujoco_replay.command_sonic_like_885(robot_q, hand, smpl_joints)


YUP_TO_ZUP = np.array(
    [
        [1.0, 0.0, 0.0],
        [0.0, 0.0, -1.0],
        [0.0, 1.0, 0.0],
    ],
    dtype=float,
)
# SMPL hip X is left. Yaw -90 deg about Z so the displayed red axis is forward.
HIP_AXIS_RZ_NEG90 = np.array(
    [
        [0.0, 1.0, 0.0],
        [-1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
    ],
    dtype=float,
)


def _mat3_to_quat_wxyz(rotation: np.ndarray) -> np.ndarray:
    matrix = np.asarray(rotation, dtype=float).reshape(3, 3)
    trace = float(matrix[0, 0] + matrix[1, 1] + matrix[2, 2])
    if trace > 0.0:
        scale = 0.5 / np.sqrt(trace + 1.0)
        quat = np.array(
            [
                0.25 / scale,
                (matrix[2, 1] - matrix[1, 2]) * scale,
                (matrix[0, 2] - matrix[2, 0]) * scale,
                (matrix[1, 0] - matrix[0, 1]) * scale,
            ],
            dtype=float,
        )
    elif matrix[0, 0] > matrix[1, 1] and matrix[0, 0] > matrix[2, 2]:
        scale = 2.0 * np.sqrt(1.0 + matrix[0, 0] - matrix[1, 1] - matrix[2, 2])
        quat = np.array(
            [
                (matrix[2, 1] - matrix[1, 2]) / scale,
                0.25 * scale,
                (matrix[0, 1] + matrix[1, 0]) / scale,
                (matrix[0, 2] + matrix[2, 0]) / scale,
            ],
            dtype=float,
        )
    elif matrix[1, 1] > matrix[2, 2]:
        scale = 2.0 * np.sqrt(1.0 + matrix[1, 1] - matrix[0, 0] - matrix[2, 2])
        quat = np.array(
            [
                (matrix[0, 2] - matrix[2, 0]) / scale,
                (matrix[0, 1] + matrix[1, 0]) / scale,
                0.25 * scale,
                (matrix[1, 2] + matrix[2, 1]) / scale,
            ],
            dtype=float,
        )
    else:
        scale = 2.0 * np.sqrt(1.0 + matrix[2, 2] - matrix[0, 0] - matrix[1, 1])
        quat = np.array(
            [
                (matrix[1, 0] - matrix[0, 1]) / scale,
                (matrix[0, 2] + matrix[2, 0]) / scale,
                (matrix[1, 2] + matrix[2, 1]) / scale,
                0.25 * scale,
            ],
            dtype=float,
        )
    norm = float(np.linalg.norm(quat))
    if not np.isfinite(norm) or norm < 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=float)
    if quat[0] < 0.0:
        quat = -quat
    return quat / norm


def _quat_wxyz_to_mat3(quat: np.ndarray) -> np.ndarray:
    qw, qx, qy, qz = np.asarray(quat, dtype=float).reshape(-1)[:4]
    norm = float(np.sqrt(qw * qw + qx * qx + qy * qy + qz * qz))
    if not np.isfinite(norm) or norm < 1e-12:
        return np.eye(3, dtype=float)
    qw, qx, qy, qz = qw / norm, qx / norm, qy / norm, qz / norm
    return np.array(
        [
            [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
            [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
            [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)],
        ],
        dtype=float,
    )


def _axis_angle_to_mat(aa: np.ndarray) -> np.ndarray:
    aa = np.asarray(aa, dtype=float).reshape(3)
    angle = float(np.linalg.norm(aa))
    if angle < 1e-12:
        return np.eye(3, dtype=float)
    x, y, z = aa / angle
    cosine, sine, one_minus = np.cos(angle), np.sin(angle), 1.0 - np.cos(angle)
    return np.array(
        [
            [one_minus * x * x + cosine, one_minus * x * y - sine * z, one_minus * x * z + sine * y],
            [one_minus * x * y + sine * z, one_minus * y * y + cosine, one_minus * y * z - sine * x],
            [one_minus * x * z - sine * y, one_minus * y * z + sine * x, one_minus * z * z + cosine],
        ],
        dtype=float,
    )


def smpl72_fk_world_pose(pose_aa: np.ndarray, root_xyz: np.ndarray) -> np.ndarray:
    """Port of QposDisplay::displaySmpl72: 72D Y-up axis-angle -> Z-up world joints."""
    pose_aa = np.asarray(pose_aa, dtype=float).reshape(SMPL_JOINT_COUNT, 3)
    root_xyz = np.asarray(root_xyz, dtype=float).reshape(3)
    global_rot = np.zeros((SMPL_JOINT_COUNT, 3, 3), dtype=float)
    positions = np.zeros((SMPL_JOINT_COUNT, 3), dtype=float)
    global_rot[0] = _axis_angle_to_mat(pose_aa[0])
    for joint in range(1, SMPL_JOINT_COUNT):
        parent = SMPL_PARENTS[joint]
        offset = SMPL_REST_YUP[joint] - SMPL_REST_YUP[parent]
        positions[joint] = positions[parent] + global_rot[parent] @ offset
        global_rot[joint] = global_rot[parent] @ _axis_angle_to_mat(pose_aa[joint])
    world = np.zeros(76, dtype=float)
    for joint in range(SMPL_JOINT_COUNT):
        world[3 * joint] = root_xyz[0] + positions[joint, 0]
        world[3 * joint + 1] = root_xyz[1] - positions[joint, 2]
        world[3 * joint + 2] = root_xyz[2] + positions[joint, 1]
    root_zup = YUP_TO_ZUP @ global_rot[0] @ YUP_TO_ZUP.T
    world[72:76] = _mat3_to_quat_wxyz(root_zup)
    return world


def _smpl_rest_offset_z_up(joint: int) -> np.ndarray:
    parent = SMPL_PARENTS[joint]
    offset = SMPL_REST_YUP[joint] - SMPL_REST_YUP[parent]
    return np.array([offset[0], -offset[2], offset[1]], dtype=float)


def _fit_joint_rotation_from_children(joint: int, observed: np.ndarray) -> np.ndarray:
    covariance = np.zeros((3, 3), dtype=float)
    child_count = 0
    for child in range(1, SMPL_JOINT_COUNT):
        if SMPL_PARENTS[child] != joint:
            continue
        rest = _smpl_rest_offset_z_up(child)
        target = observed[child] - observed[joint]
        rest_norm = float(np.linalg.norm(rest))
        target_norm = float(np.linalg.norm(target))
        if rest_norm < 1e-9 or target_norm < 1e-9:
            continue
        covariance += np.outer(target / target_norm, rest / rest_norm)
        child_count += 1
    if child_count == 0:
        return np.eye(3, dtype=float)
    u, _, vt = np.linalg.svd(covariance, full_matrices=True)
    rotation = u @ vt
    if np.linalg.det(rotation) < 0.0:
        u[:, 2] *= -1.0
        rotation = u @ vt
    return rotation


def _retarget_world_joints_to_standard_skeleton(observed: np.ndarray) -> np.ndarray:
    rotations = np.stack([_fit_joint_rotation_from_children(joint, observed) for joint in range(SMPL_JOINT_COUNT)])
    retargeted = np.zeros_like(observed)
    retargeted[0] = observed[0]
    for joint in range(1, SMPL_JOINT_COUNT):
        parent = SMPL_PARENTS[joint]
        retargeted[joint] = retargeted[parent] + rotations[parent] @ _smpl_rest_offset_z_up(joint)
    return retargeted


def smpl_pose_to_world_joints(
    smpl_pose: np.ndarray, anchor_xy: tuple[float, float], world_smpl: bool
) -> tuple[np.ndarray, np.ndarray]:
    """Port of addSmplSkeleton() joint placement in wbc_505_smpl_885_cpp/src/display.cpp."""
    pose = np.asarray(smpl_pose, dtype=float).reshape(-1)
    joints = pose[:72].reshape(SMPL_JOINT_COUNT, 3).copy()
    rotation = _quat_wxyz_to_mat3(pose[72:76] if pose.size >= 76 else np.array([1.0, 0.0, 0.0, 0.0]))
    if world_smpl:
        joints = _retarget_world_joints_to_standard_skeleton(joints)
    pelvis = joints[0].copy()
    delta_x = float(anchor_xy[0] - pelvis[0])
    delta_y = float(anchor_xy[1] - pelvis[1])
    if world_smpl:
        joints[:, 0] += delta_x
        joints[:, 1] += delta_y
    else:
        relative = joints - pelvis
        joints = relative @ rotation.T
        joints[:, 0] += pelvis[0] + delta_x
        joints[:, 1] += pelvis[1] + delta_y
        joints[:, 2] += pelvis[2]
    foot_ids = np.array([7, 8, 10, 11])
    foot_z = joints[foot_ids, 2]
    finite = foot_z[np.isfinite(foot_z)]
    if finite.size:
        joints[:, 2] += 0.02 - float(np.min(finite))
    return joints, rotation


def format_array(values: np.ndarray) -> str:
    if values.size == 0:
        return "[]"
    return np.array2string(values, precision=4, suppress_small=True, separator=", ")


def print_hand_values(index: int, frame: dict[str, Any]) -> None:
    states = frame.get("states", {})
    actions = frame.get("actions", {})
    state = np.asarray(states.get("hand_state", []), dtype=float).reshape(-1)
    action = np.asarray(actions.get("hand_cmd", []), dtype=float).reshape(-1)
    print(f"[Hand] frame={index:06d} state={format_array(state)} cmd={format_array(action)}")


def select_hand_cmd(frame: dict[str, Any], mode: str = "action") -> np.ndarray:
    """Return 12D hand vector from MCAP (Brainco raw L6+R6 / Dex1 packed)."""
    states = frame.get("states", {})
    actions = frame.get("actions", {})
    if mode == "action":
        hand = np.asarray(actions.get("hand_cmd", []), dtype=float).reshape(-1)
    else:
        hand = np.asarray(states.get("hand_state", []), dtype=float).reshape(-1)
    out = np.zeros(12, dtype=float)
    if hand.size:
        out[: min(12, hand.size)] = hand[: min(12, hand.size)]
    return out


def brainco_hand6(hand: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Split 12D hand_cmd into raw left/right 6D (no 2D broadcast)."""
    values = np.zeros(12, dtype=float)
    hand = np.asarray(hand, dtype=float).reshape(-1)
    values[: min(12, hand.size)] = hand[: min(12, hand.size)]
    return values[:6].copy(), values[6:12].copy()


def draw_hand_overlay(
    image: np.ndarray,
    hand: np.ndarray | None,
    eef: str = "brainco",
    title: str = "hand",
) -> np.ndarray:
    """Draw per-finger 6D bars (raw Brainco motors; not Psi0 2D-collapsed)."""
    if hand is None:
        return image
    eef = (eef or "brainco").strip().lower()
    left6, right6 = brainco_hand6(hand)
    if eef == "dex1":
        left6 = np.array([float(np.clip(left6[0] / 5.5, 0.0, 1.0))] * 6)
        right6 = np.array([float(np.clip(right6[0] / 5.5, 0.0, 1.0))] * 6)
    else:
        left6 = np.clip(left6, 0.0, 1.0)
        right6 = np.clip(right6, 0.0, 1.0)
    height, width = image.shape[:2]
    labels = ("Tm", "Ta", "Ix", "Md", "Rg", "Pk")
    bar_w = max(8, width // 70)
    bar_h = max(48, height // 6)
    gap = 3
    group_gap = 10
    total_w = 2 * (6 * bar_w + 5 * gap) + group_gap
    x0 = max(8, width - total_w - 12)
    y1 = height - 36
    y0 = y1 - bar_h
    cv2.putText(
        image, f"{title} {eef} 6D", (x0, y0 - 8),
        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1, cv2.LINE_AA,
    )
    for group, values in enumerate((left6, right6)):
        base = x0 + group * (6 * bar_w + 5 * gap + group_gap)
        tag = "L" if group == 0 else "R"
        cv2.putText(
            image, tag, (base - 12, y0 + 12),
            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1, cv2.LINE_AA,
        )
        for i, (ratio, label) in enumerate(zip(values, labels)):
            x = base + i * (bar_w + gap)
            cv2.rectangle(image, (x, y0), (x + bar_w, y1), (40, 40, 40), -1)
            fill = int(round(bar_h * float(ratio)))
            if fill > 0:
                cv2.rectangle(image, (x, y1 - fill), (x + bar_w, y1), (0, 165, 255), -1)
            cv2.rectangle(image, (x, y0), (x + bar_w, y1), (180, 180, 180), 1)
            cv2.putText(
                image, label, (x - 1, y1 + 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.28, (0, 255, 255), 1, cv2.LINE_AA,
            )
    return image


def resolve_mujoco_model_for_eef(model_path: str | Path, eef: str) -> str:
    """Prefer G1+Brainco URDF so finger meshes can track raw 6D hand_cmd."""
    path = Path(model_path).expanduser()
    eef = (eef or "").strip().lower()
    if eef == "brainco" and DEFAULT_BRAINCO_MUJOCO_MODEL.is_file():
        if path.resolve() == DEFAULT_MUJOCO_MODEL.resolve() or not path.is_file():
            return str(DEFAULT_BRAINCO_MUJOCO_MODEL)
    return str(path)


def draw_label(frame: np.ndarray, text: str, x: int = 12, y: int = 30) -> np.ndarray:
    cv2.putText(frame, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(frame, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 0), 2, cv2.LINE_AA)
    return frame


def episode_prompt(text: dict[str, Any] | None) -> str:
    if not isinstance(text, dict):
        return ""
    for key in ("goal", "prompt", "instruction", "task"):
        value = text.get(key)
        if isinstance(value, str) and value.strip():
            return " ".join(value.split())
    return ""


def _wrap_prompt_lines(text: str, max_width: int, font: int, scale: float, thickness: int, max_lines: int = 3) -> list[str]:
    tokens = text.split() if any(ch.isspace() for ch in text) else list(text)
    joiner = " " if any(ch.isspace() for ch in text) else ""
    lines: list[str] = []
    current = ""
    overflow = False
    for token in tokens:
        candidate = token if not current else f"{current}{joiner}{token}"
        width = cv2.getTextSize(candidate, font, scale, thickness)[0][0]
        if current and width > max_width:
            lines.append(current)
            current = token
            if len(lines) == max_lines:
                overflow = True
                current = ""
                break
        else:
            current = candidate
    if current and len(lines) < max_lines:
        lines.append(current)
    elif current:
        overflow = True
    if overflow and lines:
        last = lines[-1].rstrip()
        while last and cv2.getTextSize(last + "...", font, scale, thickness)[0][0] > max_width:
            last = last[:-1]
        lines[-1] = last.rstrip() + "..."
    return lines or [text]


def draw_prompt_banner(image: np.ndarray, prompt: str) -> np.ndarray:
    if not prompt:
        return image
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.72
    thickness = 2
    pad_x, pad_y = 12, 10
    labeled = f"prompt: {prompt}"
    lines = _wrap_prompt_lines(labeled, max(40, image.shape[1] - 2 * pad_x), font, scale, thickness)
    _, glyph_h = cv2.getTextSize("Ag", font, scale, thickness)[0]
    line_h = glyph_h + 10
    banner_h = pad_y * 2 + line_h * len(lines)
    banner = np.full((banner_h, image.shape[1], 3), 36, dtype=np.uint8)
    y = pad_y + glyph_h
    for line in lines:
        cv2.putText(banner, line, (pad_x, y), font, scale, (0, 0, 0), thickness + 2, cv2.LINE_AA)
        cv2.putText(banner, line, (pad_x, y), font, scale, (0, 255, 255), thickness, cv2.LINE_AA)
        y += line_h
    return np.vstack((banner, image))


def _resize_to(image: np.ndarray, width: int, height: int) -> np.ndarray:
    if image.shape[1] == width and image.shape[0] == height:
        return image
    return cv2.resize(image, (int(width), int(height)), interpolation=cv2.INTER_LINEAR)


def render_frame(
    frame: dict[str, Any],
    episode_name: str,
    index: int,
    total: int,
    paused: bool,
    scale: float,
    elapsed_seconds: float,
    duration_seconds: float,
    speed: float,
    mujoco_replay: Any | None = None,
    prompt: str = "",
    hand_885: np.ndarray | None = None,
    hand_sonic: np.ndarray | None = None,
    eef: str = "brainco",
    hand_title: str = "885 hand",
    robot_label: str | None = None,
    camera_tiles: list[np.ndarray] | None = None,
) -> np.ndarray:
    comparison = mujoco_replay is not None and getattr(mujoco_replay, "sonic_data", None) is not None
    panels = []
    has_cameras = CAMERA_STRIP_KEY in frame.get("colors", {})
    if camera_tiles is not None or has_cameras:
        images = list(camera_tiles) if camera_tiles is not None else camera_images(frame)
        if len(images) < 4:
            raise ValueError(f"need 4 camera tiles, got {len(images)}")
        status = "PAUSED" if paused else "PLAY"
        top = np.hstack(images[:2])
        bottom = np.hstack(images[2:4])
        tile_w = top.shape[1] // 2
        draw_label(top, f"{CAMERA_LABELS[0]} | {status} | {index + 1}/{total}", 12)
        draw_label(top, f"{CAMERA_LABELS[1]} | {status} | {index + 1}/{total}", 12 + tile_w)
        draw_label(bottom, f"{CAMERA_LABELS[2]} | {status}", 12)
        draw_label(bottom, f"{CAMERA_LABELS[3]} | {status}", 12 + tile_w)
        if top.shape[1] != bottom.shape[1]:
            width = max(top.shape[1], bottom.shape[1])
            top = _resize_to(top, width, top.shape[0])
            bottom = _resize_to(bottom, width, bottom.shape[0])
        if top.shape[0] != bottom.shape[0]:
            height = max(top.shape[0], bottom.shape[0])
            top = _resize_to(top, top.shape[1], height)
            bottom = _resize_to(bottom, bottom.shape[1], height)
        panels.append(np.vstack((top, bottom)))
    if mujoco_replay is not None and getattr(mujoco_replay, "renderer", None) is not None:
        size = panels[0].shape[0] if panels else 640
        robot = mujoco_replay.render_bgr(height=size, width=size)
        has_smpl = getattr(mujoco_replay, "has_smpl", False)
        if robot_label is not None:
            label = robot_label
        elif comparison:
            label = "885 recorded G1 + SMPL" if has_smpl else "885 recorded G1"
        else:
            label = "g1 + smpl" if has_smpl else "g1 state"
        panels.append(draw_label(robot, label))
        if hand_885 is not None:
            draw_hand_overlay(panels[-1], hand_885, eef=eef, title=hand_title)
        if comparison:
            sonic = mujoco_replay.render_sonic_bgr(size)
            sonic_label = (
                "SONIC G1 + SMPL"
                if getattr(mujoco_replay, "has_sonic_smpl", False)
                else "SONIC G1 / MuJoCo"
            )
            panels.append(draw_label(sonic, sonic_label))
            if hand_sonic is not None:
                draw_hand_overlay(panels[-1], hand_sonic, eef=eef, title="SONIC hand")
    if not panels:
        raise ValueError("nothing to render: no cameras and no MuJoCo panel")
    display = np.hstack(panels)
    footer = (
        f"{episode_name} | {elapsed_seconds:.2f}/{duration_seconds:.2f}s | "
        f"speed={speed:.2f}x" + (" | PAUSED" if comparison and paused else "")
    )
    cv2.putText(display, footer, (12, display.shape[0] - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(display, footer, (12, display.shape[0] - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2, cv2.LINE_AA)
    display = draw_prompt_banner(display, prompt)
    if scale != 1.0:
        display = cv2.resize(display, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
    return display


def _prepare_mujoco_urdf(urdf_path: Path) -> Path:
    """Rewrite mesh paths and enable floating pelvis for G1(+Brainco) URDFs."""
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

    has_floating = any(
        joint.attrib.get("type") == "floating" for joint in root.findall("joint")
    )
    has_pelvis = root.find("./link[@name='pelvis']") is not None
    if has_pelvis and not has_floating:
        # Unitree Brainco URDFs keep the floating joint commented; MuJoCo needs it
        # so recorded base xyz/quat can drive the mesh (fingers stay relative).
        world = ET.Element("link", {"name": "world"})
        floating = ET.Element("joint", {"name": "floating_base_joint", "type": "floating"})
        ET.SubElement(floating, "parent", {"link": "world"})
        ET.SubElement(floating, "child", {"link": "pelvis"})
        insert_at = 0
        for index, child in enumerate(list(root)):
            if child.tag in {"link", "joint"}:
                insert_at = index
                break
            insert_at = index + 1
        root.insert(insert_at, world)
        root.insert(insert_at + 1, floating)
        changed = True

    if not changed:
        return urdf_path
    out_dir = Path(tempfile.gettempdir()) / "unitree_g1_replay_mujoco"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{urdf_path.stem}_mujoco.urdf"
    tree.write(out_path, encoding="unicode")
    return out_path


# Back-compat alias for older call sites / imports.
_resolve_urdf_mesh_paths = _prepare_mujoco_urdf


def _add_replay_ground_scene(spec: Any) -> None:
    """Attach the same checker floor / light / skybox used by g1_mocap_29dof.xml."""
    import mujoco

    tex_sky = spec.add_texture()
    tex_sky.type = mujoco.mjtTexture.mjTEXTURE_SKYBOX
    tex_sky.builtin = mujoco.mjtBuiltin.mjBUILTIN_GRADIENT
    tex_sky.rgb1 = [1.0, 1.0, 1.0]
    tex_sky.rgb2 = [1.0, 1.0, 1.0]
    tex_sky.width = 800
    tex_sky.height = 800

    tex = spec.add_texture()
    tex.name = "groundplane"
    tex.type = mujoco.mjtTexture.mjTEXTURE_2D
    tex.builtin = mujoco.mjtBuiltin.mjBUILTIN_CHECKER
    tex.mark = mujoco.mjtMark.mjMARK_EDGE
    tex.rgb1 = [1.0, 1.0, 1.0]
    tex.rgb2 = [1.0, 1.0, 1.0]
    tex.markrgb = [0.0, 0.0, 0.0]
    tex.width = 300
    tex.height = 300

    mat = spec.add_material()
    mat.name = "groundplane"
    mat.texuniform = True
    mat.texrepeat = [5.0, 5.0]
    mat.reflectance = 0.0
    slots = [""] * 10
    slots[0] = "groundplane"
    mat.textures = slots

    floor = spec.worldbody.add_geom()
    floor.name = "floor"
    floor.type = mujoco.mjtGeom.mjGEOM_PLANE
    floor.size = [0.0, 0.0, 0.01]
    floor.material = "groundplane"
    floor.contype = 1
    floor.conaffinity = 0
    floor.priority = 1
    floor.friction = [0.6, 0.005, 0.0001]
    floor.condim = 3

    light = spec.worldbody.add_light()
    light.diffuse = [0.5, 0.5, 0.5]
    light.pos = [-3.0, -3.0, 5.0]
    light.dir = [3.0, 3.0, -5.0]
    light.castshadow = True


def _load_mujoco_model(mujoco: Any, model_file: Path):
    """Load XML as-is; for URDFs enable floating base + replay ground scene."""
    if model_file.suffix.lower() == ".xml":
        return mujoco.MjModel.from_xml_path(str(model_file))
    prepared = _prepare_mujoco_urdf(model_file)
    try:
        spec = mujoco.MjSpec.from_file(str(prepared))
    except Exception:
        return mujoco.MjModel.from_xml_path(str(prepared))
    # Skip if a floor geom is already present (custom scene URDFs).
    has_floor = any(geom.name == "floor" for geom in spec.worldbody.geoms)
    if not has_floor:
        _add_replay_ground_scene(spec)
    return spec.compile()


def _scrub_decor_geom(geom: Any) -> None:
    """Clear leftover mjvGeom fields, matching display.cpp scrubDecorGeom()."""
    try:
        geom.label = ""
    except Exception:
        pass
    for name, value in (
        ("matid", -1),
        ("objtype", 0),
        ("objid", -1),
        ("dataid", -1),
        ("segid", -1),
        ("emission", 0.0),
        ("specular", 0.5),
        ("shininess", 0.5),
        ("reflectance", 0.0),
    ):
        try:
            setattr(geom, name, value)
        except Exception:
            pass
    try:
        import mujoco

        geom.category = int(mujoco.mjtCatBit.mjCAT_DECOR)
    except Exception:
        try:
            geom.category = 4
        except Exception:
            pass


def add_smpl_skeleton_to_scene(mujoco: Any, scene: Any, joints: np.ndarray, root_axes: np.ndarray) -> None:
    """Draw the SMPL skeleton and its world-space root axes."""
    left_rgba = np.array([0.10, 0.45, 1.00, 1.0], dtype=np.float32)
    right_rgba = np.array([1.00, 0.28, 0.20, 1.0], dtype=np.float32)
    mid_rgba = np.array([0.90, 0.90, 0.90, 1.0], dtype=np.float32)
    joint_rgba = np.array([1.00, 0.82, 0.10, 1.0], dtype=np.float32)
    bone_radius = 0.010
    joint_radius = 0.025
    identity = np.eye(3, dtype=np.float64).reshape(9)

    def _next_geom() -> Any | None:
        if int(scene.ngeom) >= int(scene.maxgeom):
            return None
        index = int(scene.ngeom)
        scene.ngeom = index + 1
        return scene.geoms[index]

    for start, end in SMPL_BONES:
        geom = _next_geom()
        if geom is None:
            return
        rgba = left_rgba if start in SMPL_LEFT else right_rgba if start in SMPL_RIGHT else mid_rgba
        mujoco.mjv_initGeom(
            geom,
            mujoco.mjtGeom.mjGEOM_CAPSULE,
            np.zeros(3, dtype=np.float64),
            np.zeros(3, dtype=np.float64),
            identity.copy(),
            rgba,
        )
        mujoco.mjv_connector(
            geom,
            mujoco.mjtGeom.mjGEOM_CAPSULE,
            bone_radius,
            np.asarray(joints[start], dtype=np.float64),
            np.asarray(joints[end], dtype=np.float64),
        )
        geom.rgba[:] = rgba
        _scrub_decor_geom(geom)

    for joint in joints:
        geom = _next_geom()
        if geom is None:
            return
        mujoco.mjv_initGeom(
            geom,
            mujoco.mjtGeom.mjGEOM_SPHERE,
            np.array([joint_radius, joint_radius, joint_radius], dtype=np.float64),
            np.asarray(joint, dtype=np.float64),
            identity.copy(),
            joint_rgba,
        )
        _scrub_decor_geom(geom)

    origin = np.asarray(joints[0], dtype=np.float64)
    axis_len = 0.22
    axis_colors = (
        np.array([1.0, 0.0, 0.0, 1.0], dtype=np.float32),
        np.array([0.0, 1.0, 0.0, 1.0], dtype=np.float32),
        np.array([0.2, 0.35, 1.0, 1.0], dtype=np.float32),
    )
    for axis, color in enumerate(axis_colors):
        geom = _next_geom()
        if geom is None:
            return
        tip = origin + axis_len * root_axes[:, axis]
        mujoco.mjv_initGeom(
            geom,
            mujoco.mjtGeom.mjGEOM_CAPSULE,
            np.zeros(3, dtype=np.float64),
            np.zeros(3, dtype=np.float64),
            identity.copy(),
            color,
        )
        mujoco.mjv_connector(
            geom,
            mujoco.mjtGeom.mjGEOM_CAPSULE,
            bone_radius * 1.6,
            origin,
            np.asarray(tip, dtype=np.float64),
        )
        geom.rgba[:] = color
        _scrub_decor_geom(geom)


class G1MujocoReplay:
    """MuJoCo replay that can render offscreen into the camera window."""

    def __init__(
        self,
        model_path: str,
        offscreen: bool = False,
        *,
        comparison: bool = False,
        quiet: bool = False,
    ) -> None:
        if offscreen and "mujoco" not in sys.modules:
            os.environ["MUJOCO_GL"] = "egl"
        try:
            import mujoco
        except Exception as exc:
            raise MujocoReplayError(
                "failed to import mujoco; install it with `python -m pip install mujoco`"
            ) from exc

        self._mujoco = mujoco
        self.quiet = quiet
        model_file = Path(model_path).expanduser().resolve()
        if not model_file.is_file():
            raise MujocoReplayError(f"MuJoCo model not found: {model_file}")
        try:
            self.model = _load_mujoco_model(mujoco, model_file)
        except Exception as exc:
            raise MujocoReplayError(f"failed to load MuJoCo model {model_file}: {exc}") from exc
        self.data = mujoco.MjData(self.model)
        self.sonic_data = mujoco.MjData(self.model) if comparison else None
        self.hand_cmd = np.zeros(12, dtype=float)
        self.sonic_hand_cmd = np.zeros(12, dtype=float)
        self._qpos_by_joint: dict[str, int] = {}
        self._lower_by_joint: dict[str, float] = {}
        self._upper_by_joint: dict[str, float] = {}
        self._hand_qpos_by_joint: dict[str, int] = {}
        self._free_qpos_adr: int | None = None
        missing: list[str] = []
        for joint_id in range(int(self.model.njnt)):
            if int(self.model.jnt_type[joint_id]) == int(mujoco.mjtJoint.mjJNT_FREE):
                self._free_qpos_adr = int(self.model.jnt_qposadr[joint_id])
                break
        for name in G1_HINGE_JOINTS:
            joint_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
            if joint_id < 0:
                missing.append(name)
                continue
            self._qpos_by_joint[name] = int(self.model.jnt_qposadr[joint_id])
            limited = bool(self.model.jnt_limited[joint_id])
            self._lower_by_joint[name] = float(self.model.jnt_range[joint_id, 0]) if limited else -np.inf
            self._upper_by_joint[name] = float(self.model.jnt_range[joint_id, 1]) if limited else np.inf
        if missing:
            raise MujocoReplayError(f"G1 model missing replay joints: {missing}")
        if self._free_qpos_adr is None:
            raise MujocoReplayError(
                f"G1 model has no freejoint/floating base (nq={self.model.nq}): {model_file}"
            )

        actuated = [n for side in BRAINCO_HAND_JOINTS for n in side]
        distal = [distal for distal, _ in BRAINCO_DISTAL_FROM_PROXIMAL.values()]
        for name in (*actuated, *distal):
            joint_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
            if joint_id < 0:
                continue
            self._hand_qpos_by_joint[name] = int(self.model.jnt_qposadr[joint_id])
        self.has_brainco_hands = all(name in self._hand_qpos_by_joint for name in actuated)
        if self.has_brainco_hands and not self.quiet:
            print(f"[MuJoCo] Brainco hand DOFs enabled ({len(actuated)} actuated + distal mimics)")

        self.viewer = None
        self.renderer = None
        self._camera = None
        self._closed = False
        self.has_smpl = False
        self.has_sonic_smpl = False
        self._smpl_source = ""
        self._sonic_smpl_source = ""
        self._smpl_world = False
        self._smpl_joints: np.ndarray | None = None
        self._smpl_root_R: np.ndarray | None = None
        self._smpl_offset_xy: tuple[float, float] | None = None
        self._sonic_smpl_offset_xy: tuple[float, float] | None = None
        self._sonic_smpl_joints: np.ndarray | None = None
        self._sonic_smpl_root_R: np.ndarray | None = None
        if offscreen:
            render_w = render_h = 640 if comparison else 960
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
            cam.lookat[:] = (0.0, 0.0, 0.45)
            cam.distance = 3.4
            cam.azimuth = 0.0
            cam.elevation = -18.0
            self._camera = cam
            if not self.quiet:
                print(f"[MuJoCo] 已拼入相机窗口（无独立 MuJoCo 窗口）: {model_file}")
        else:
            try:
                import mujoco.viewer
            except Exception as exc:
                raise MujocoReplayError(
                    "failed to import mujoco.viewer; install it with `python -m pip install mujoco`"
                ) from exc
            self.viewer = mujoco.viewer.launch_passive(self.model, self.data)
            if not self.quiet:
                print(f"[MuJoCo] viewer started with model: {model_file}")
        rest = np.zeros(G1_QPOS_SIZE, dtype=float)
        rest[2] = 0.793
        rest[3] = 1.0
        self.command(rest, np.asarray([], dtype=float))

    def _apply_qpos(self, data: Any, q: np.ndarray) -> None:
        """Write 36D G1 state by freejoint + named body hinges (hand joints untouched)."""
        q = np.asarray(q, dtype=float).reshape(-1)
        if q.size < G1_QPOS_SIZE:
            raise MujocoReplayError(f"G1 qpos has {q.size} values; expected {G1_QPOS_SIZE}")
        adr = int(self._free_qpos_adr or 0)
        data.qpos[adr : adr + 7] = q[:7]
        if float(np.linalg.norm(data.qpos[adr + 3 : adr + 7])) < 1e-9:
            data.qpos[adr + 3] = 1.0
        for name, value in zip(G1_HINGE_JOINTS, q[7:G1_QPOS_SIZE]):
            qpos_id = self._qpos_by_joint[name]
            data.qpos[qpos_id] = float(
                np.clip(value, self._lower_by_joint[name], self._upper_by_joint[name])
            )

    def _apply_brainco_hand(self, data: Any, hand: np.ndarray | None) -> None:
        """Drive Brainco finger meshes from raw 6D×2 hand_cmd (no 2D broadcast)."""
        if not self.has_brainco_hands or hand is None:
            return
        left6, right6 = brainco_hand6(hand)
        for side_idx, hand6 in enumerate((left6, right6)):
            for joint_name, cmd in zip(BRAINCO_HAND_JOINTS[side_idx], hand6):
                qadr = self._hand_qpos_by_joint.get(joint_name)
                if qadr is None:
                    continue
                joint_id = self._mujoco.mj_name2id(
                    self.model, self._mujoco.mjtObj.mjOBJ_JOINT, joint_name
                )
                lo = float(self.model.jnt_range[joint_id, 0]) if self.model.jnt_limited[joint_id] else 0.0
                hi = float(self.model.jnt_range[joint_id, 1]) if self.model.jnt_limited[joint_id] else 1.0
                ratio = float(np.clip(cmd, 0.0, 1.0))
                q = lo + ratio * (hi - lo)
                data.qpos[qadr] = q
                mimic = BRAINCO_DISTAL_FROM_PROXIMAL.get(joint_name)
                if mimic is None:
                    continue
                distal_name, mult = mimic
                dadr = self._hand_qpos_by_joint.get(distal_name)
                if dadr is None:
                    continue
                dj = self._mujoco.mj_name2id(
                    self.model, self._mujoco.mjtObj.mjOBJ_JOINT, distal_name
                )
                dq = q * float(mult)
                if dj >= 0 and self.model.jnt_limited[dj]:
                    dq = float(
                        np.clip(
                            dq,
                            self.model.jnt_range[dj, 0],
                            self.model.jnt_range[dj, 1],
                        )
                    )
                data.qpos[dadr] = dq

    def _update_camera_lookat(self) -> None:
        if self._camera is None:
            return
        free = int(self._free_qpos_adr or 0)
        lookat = np.array(
            [float(self.data.qpos[free + 0]), float(self.data.qpos[free + 1]), 0.45],
            dtype=float,
        )
        if self._smpl_joints is not None:
            pelvis = self._smpl_joints[0]
            lookat[0] = 0.5 * (lookat[0] + float(pelvis[0]))
            lookat[1] = 0.5 * (lookat[1] + float(pelvis[1]))
        self._camera.lookat[:] = lookat

    def command(
        self,
        q: np.ndarray,
        hand: np.ndarray,
        smpl_pose: np.ndarray | None = None,
        smpl_world: bool = False,
        smpl_source: str = "",
    ) -> None:
        self.hand_cmd = np.asarray(hand, dtype=float).reshape(-1)
        self._apply_qpos(self.data, q)
        self._apply_brainco_hand(self.data, self.hand_cmd if self.hand_cmd.size else None)
        fwd = getattr(self._mujoco, "mj_fwdPosition", self._mujoco.mj_forward)
        fwd(self.model, self.data)
        free = int(self._free_qpos_adr or 0)
        if smpl_pose is not None:
            if self._smpl_offset_xy is None:
                robot_R = _quat_wxyz_to_mat3(self.data.qpos[free + 3 : free + 7])
                # Stand the skeleton to the robot's left, close enough that both
                # share the same ground plane in the fixed camera view.
                self._smpl_offset_xy = (0.55 * float(robot_R[0, 1]), 0.55 * float(robot_R[1, 1]))
            offset = self._smpl_offset_xy or (0.0, 0.55)
            anchor = (
                float(self.data.qpos[free + 0]) + offset[0],
                float(self.data.qpos[free + 1]) + offset[1],
            )
            self._smpl_joints, rotation = smpl_pose_to_world_joints(smpl_pose, anchor, smpl_world)
            self._smpl_root_R = HIP_AXIS_RZ_NEG90 @ rotation
            self._smpl_world = smpl_world
            if smpl_source and smpl_source != self._smpl_source and not self.quiet:
                print(
                    f"[MuJoCo] overlay SMPL skeleton from actions.{smpl_source} "
                    f"({'world FK' if smpl_world else '82D frame'}), "
                    "matching wbc_505_smpl_885_cpp/src/display.cpp"
                )
            self._smpl_source = smpl_source
            self.has_smpl = True
        self._update_camera_lookat()
        self.sync()

    def command_sonic_like_885(
        self,
        q: np.ndarray,
        hand: np.ndarray,
        smpl_joints_local: np.ndarray,
        *,
        source: str = "sonic_smpl_joints",
    ) -> None:
        """Single-panel SONIC replay using the same robot/skeleton standing as 885."""
        self.hand_cmd = np.asarray(hand, dtype=float).reshape(-1)
        self._apply_qpos(self.data, q)
        self._apply_brainco_hand(self.data, self.hand_cmd if self.hand_cmd.size else None)
        fwd = getattr(self._mujoco, "mj_fwdPosition", self._mujoco.mj_forward)
        fwd(self.model, self.data)
        free = int(self._free_qpos_adr or 0)
        if self._smpl_offset_xy is None:
            robot_R = _quat_wxyz_to_mat3(self.data.qpos[free + 3 : free + 7])
            self._smpl_offset_xy = (0.55 * float(robot_R[0, 1]), 0.55 * float(robot_R[1, 1]))
        joints, rotation = place_sonic_smpl_joints(
            smpl_joints_local, q, offset_xy=self._smpl_offset_xy
        )
        self._smpl_joints = joints
        self._smpl_root_R = rotation
        self._smpl_world = True
        if source and source != self._smpl_source:
            if not self.quiet:
                print(f"[MuJoCo] overlay SONIC SMPL skeleton from {source} (885 standing layout)")
            self._smpl_source = source
        self.has_smpl = True
        self._update_camera_lookat()
        self.sync()

    def _draw_smpl(self, scene: Any, replace: bool) -> None:
        if self._smpl_joints is None or self._smpl_root_R is None or scene is None:
            return
        if replace:
            scene.ngeom = 0
        add_smpl_skeleton_to_scene(self._mujoco, scene, self._smpl_joints, self._smpl_root_R)

    def render_bgr(self, height: int, width: int) -> np.ndarray:
        if self.renderer is None:
            raise MujocoReplayError("offscreen renderer is not available")
        self.renderer.update_scene(self.data, camera=self._camera)
        self._draw_smpl(self.renderer.scene, replace=False)
        rgb = self.renderer.render()
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        return _resize_to(bgr, width, height)

    def command_sonic(
        self,
        q: np.ndarray,
        hand: np.ndarray | None = None,
        smpl_joints: np.ndarray | None = None,
    ) -> None:
        if self.sonic_data is None:
            raise MujocoReplayError("SONIC comparison buffer is not enabled")
        self._apply_qpos(self.sonic_data, q)
        if hand is not None:
            self.sonic_hand_cmd = np.asarray(hand, dtype=float).reshape(-1)
            self._apply_brainco_hand(self.sonic_data, self.sonic_hand_cmd)
        fwd = getattr(self._mujoco, "mj_fwdPosition", self._mujoco.mj_forward)
        fwd(self.model, self.sonic_data)
        if smpl_joints is not None and np.any(np.isfinite(smpl_joints)):
            free = int(self._free_qpos_adr or 0)
            if self._sonic_smpl_offset_xy is None:
                robot_R = _quat_wxyz_to_mat3(self.sonic_data.qpos[free + 3 : free + 7])
                self._sonic_smpl_offset_xy = (
                    0.55 * float(robot_R[0, 1]),
                    0.55 * float(robot_R[1, 1]),
                )
            joints, rotation = place_sonic_smpl_joints(
                smpl_joints, q, offset_xy=self._sonic_smpl_offset_xy
            )
            self._sonic_smpl_joints = joints
            self._sonic_smpl_root_R = rotation
            if not self.has_sonic_smpl and not self.quiet:
                print("[MuJoCo] overlay SONIC SMPL on sync right panel (885 standing layout)")
            self.has_sonic_smpl = True
            self._sonic_smpl_source = "sonic_smpl_joints"

    def render_sonic_bgr(self, size: int) -> np.ndarray:
        """Render SONIC panel with the same camera lookat policy as the 885 panel."""
        lookat = self._camera.lookat.copy()
        free = int(self._free_qpos_adr or 0)
        sonic_lookat = np.array(
            [float(self.sonic_data.qpos[free + 0]), float(self.sonic_data.qpos[free + 1]), 0.45],
            dtype=float,
        )
        if self._sonic_smpl_joints is not None:
            pelvis = self._sonic_smpl_joints[0]
            sonic_lookat[0] = 0.5 * (sonic_lookat[0] + float(pelvis[0]))
            sonic_lookat[1] = 0.5 * (sonic_lookat[1] + float(pelvis[1]))
        self._camera.lookat[:] = sonic_lookat
        try:
            self.renderer.update_scene(self.sonic_data, camera=self._camera)
            if self._sonic_smpl_joints is not None and self._sonic_smpl_root_R is not None:
                add_smpl_skeleton_to_scene(
                    self._mujoco,
                    self.renderer.scene,
                    self._sonic_smpl_joints,
                    self._sonic_smpl_root_R,
                )
            bgr = cv2.cvtColor(self.renderer.render(), cv2.COLOR_RGB2BGR)
            return _resize_to(bgr, size, size)
        finally:
            self._camera.lookat[:] = lookat

    def sync(self) -> None:
        if self.viewer is not None and self.viewer.is_running():
            user_scn = getattr(self.viewer, "user_scn", None)
            if user_scn is not None:
                self._draw_smpl(user_scn, replace=True)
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


def discover_episode_paths(start_episode: Path) -> list[Path]:
    start = start_episode.expanduser().resolve()
    if not start.is_file():
        raise FileNotFoundError(f"MCAP file not found: {start}")
    paths = sorted(start.parent.glob("*.mcap"))
    return paths if paths else [start]


def next_episode_path(paths: list[Path], current: Path, step: int, loop: bool) -> Path | None:
    if not paths:
        return None
    current = current.resolve()
    try:
        position = paths.index(current)
    except ValueError:
        position = min(range(len(paths)), key=lambda index: abs(index))
    target = position + step
    if 0 <= target < len(paths):
        return paths[target]
    if loop:
        return paths[0] if step > 0 else paths[-1]
    return None


def episode_frame_bounds(frames: list[dict[str, Any]], args: argparse.Namespace, episode_name: str) -> tuple[int, int]:
    range_start = max(0, int(args.start_frame))
    end = len(frames) if args.end_frame < 0 else min(len(frames), int(args.end_frame) + 1)
    if range_start >= end:
        raise SystemExit(f"Selected frame range is empty for {episode_name}")
    return range_start, end


def load_validated_episode(path: Path) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any], dict[str, Any]]:
    frames, info, text = load_episode(path)
    validate_episode(frames, info)
    stats = episode_statistics(frames, info)
    return frames, info, text, stats


def print_episode_header(path: Path, frames: list[dict[str, Any]], info: dict[str, Any], text: dict[str, Any], stats: dict[str, Any], args: argparse.Namespace) -> None:
    goal = text.get("goal", "")
    range_start, end = episode_frame_bounds(frames, args, path.name)
    fallback_hz = float(args.hz or stats["metadata_hz"])
    timing = args.timing
    if timing == "recorded" and not stats["valid_timing"]:
        timing = "fixed"
    print(f"[MCAP] {path}")
    print(f"[MCAP] frames={len(frames)}, goal={goal!r}")
    print(
        f"[MCAP] robot={info.get('robot', 'g1')!r}, eef={info.get('eef', '')!r}, "
        f"smpl_dim={info.get('smpl_dim', '')}"
    )
    print(f"[MCAP] cameras={CAMERA_STRIP_KEY} -> {list(CAMERA_LABELS)}")
    print_episode_statistics(frames, stats)
    print(
        f"[Replay] timing={timing}, fallback_hz={fallback_hz:.3f}, "
        f"speed={args.speed:.2f}x, frames={range_start}-{end - 1}"
    )


def load_sonic_comparison_rollout(
    path: Path, *, episode_idx: int = 0
) -> dict[str, np.ndarray | str]:
    """Load SONIC comparison fields from a LeRobot v3 dataset directory."""
    path = Path(path).expanduser().resolve()
    from utils.lerobot_v3_sonic import is_lerobot_v3_dataset, load_lerobot_v3_comparison

    if not is_lerobot_v3_dataset(path):
        raise FileNotFoundError(f"not a LeRobot v3 dataset: {path}")
    data = load_lerobot_v3_comparison(path, episode_idx=episode_idx)
    return {
        "source_time_s": np.asarray(data["source_time_s"], dtype=np.float64),
        "time_s": np.asarray(data["time_s"], dtype=np.float64),
        "robot_qpos": np.asarray(data["robot_qpos"], dtype=float),
        "hand_cmd": np.asarray(data["hand_cmd"], dtype=float),
        "smpl_joints": np.asarray(data["smpl_joints"], dtype=float),
        "eef": str(data["eef"]),
        "source_frame_index": np.asarray(data["source_frame_index"], dtype=np.int64),
        "source_sample_time_ns": np.asarray(data["source_sample_time_ns"], dtype=np.int64),
    }


def _validate_sonic_rollout_arrays(
    time_s: np.ndarray,
    sonic_qpos: np.ndarray,
    sonic_hand: np.ndarray,
    smpl_joints: np.ndarray,
) -> None:
    if (
        time_s.ndim != 1 or not len(time_s)
        or sonic_qpos.shape != (len(time_s), G1_QPOS_SIZE) or not np.isfinite(sonic_qpos).all()
        or sonic_hand.shape != (len(time_s), 12) or not np.isfinite(sonic_hand).all()
        or smpl_joints.shape != (len(time_s), SMPL_JOINT_COUNT, 3)
        or not np.isfinite(time_s).all()
        or time_s[0] != 0
        or (len(time_s) > 1 and np.any(np.diff(time_s) <= 0))
    ):
        raise ValueError("invalid SONIC timeline, G1 state, hand_cmd, or smpl_joints")


def _sonic_standalone_bundle(
    rollout: dict[str, np.ndarray | str],
    args: argparse.Namespace,
    episode_name: str,
) -> dict[str, Any]:
    """Build a SONIC-only playback bundle (no 885/Unitree MCAP alignment)."""
    time_s = np.asarray(rollout["time_s"], dtype=np.float64)
    sonic_qpos = np.asarray(rollout["robot_qpos"], dtype=float)
    sonic_hand = np.asarray(rollout["hand_cmd"], dtype=float)
    smpl_joints = np.asarray(rollout["smpl_joints"], dtype=float)
    _validate_sonic_rollout_arrays(time_s, sonic_qpos, sonic_hand, smpl_joints)
    first_tick, end = episode_frame_bounds(
        [{"idx": i} for i in range(len(time_s))], args, episode_name
    )
    last_tick = max(first_tick, end - 1)
    source_time = np.asarray(rollout["source_time_s"], dtype=np.float64)
    source_frame_index = np.asarray(rollout.get("source_frame_index", []), dtype=np.int64)
    if source_time.size == 0:
        source_time = time_s.copy()
        source_indices = np.arange(len(time_s), dtype=np.int64)
    else:
        # Map 50 Hz control ticks back onto the source (often 30 Hz) timeline for cameras.
        source_indices = np.clip(
            np.searchsorted(source_time, time_s, side="right") - 1,
            0,
            len(source_time) - 1,
        ).astype(np.int64)
        if source_frame_index.size == len(source_time):
            source_indices = source_frame_index[source_indices]
    return {
        "source_time": source_time,
        "time_s": time_s,
        "sonic_qpos": sonic_qpos,
        "sonic_hand": sonic_hand,
        "smpl_joints": smpl_joints,
        "first_tick": first_tick,
        "last_tick": last_tick,
        "source_indices": source_indices,
    }


def _aligned_sonic_bundle(
    frames: list[dict[str, Any]],
    rollout: dict[str, np.ndarray | str],
    args: argparse.Namespace,
    episode_name: str,
) -> dict[str, Any]:
    source_time = np.asarray(rollout["source_time_s"], dtype=np.float64)
    time_s = np.asarray(rollout["time_s"], dtype=np.float64)
    sonic_qpos = np.asarray(rollout["robot_qpos"], dtype=float)
    sonic_hand = np.asarray(rollout["hand_cmd"], dtype=float)
    smpl_joints = np.asarray(rollout["smpl_joints"], dtype=float)
    indices = [int(frame.get("idx", i)) for i, frame in enumerate(frames)]
    timestamps = [frame_timestamp_ns(frame) or 0 for frame in frames]
    if source_time.size == 0 or np.asarray(rollout["source_frame_index"]).size == 0:
        raise ValueError(
            "SONIC LeRobot v3 episode is missing source_* alignment; "
            "re-run 885_to_sonic_convert.py (needs robot_qpos + source timeline)"
        )
    if not (
        np.array_equal(rollout["source_frame_index"], indices)
        and np.array_equal(rollout["source_sample_time_ns"], timestamps)
    ):
        raise ValueError("SONIC data frame IDs or timestamps do not match this 885 MCAP")
    _validate_sonic_rollout_arrays(time_s, sonic_qpos, sonic_hand, smpl_joints)
    if (
        source_time.shape != (len(frames),)
        or not np.isfinite(source_time).all()
        or source_time[0] != 0
        or np.any(np.diff(source_time) <= 0)
    ):
        raise ValueError("invalid SONIC source timeline for MCAP alignment")
    first, end = episode_frame_bounds(frames, args, episode_name)
    first_tick = min(int(np.searchsorted(time_s, source_time[first])), len(time_s) - 1)
    end_tick = (int(np.searchsorted(time_s, source_time[end])) if end < len(frames) else len(time_s))
    last_tick = max(first_tick, end_tick - 1)
    source_indices = np.clip(np.searchsorted(source_time, time_s, side="right") - 1, first, end - 1)
    if end == len(frames):
        source_indices[-1] = end - 1
    return {
        "source_time": source_time,
        "time_s": time_s,
        "sonic_qpos": sonic_qpos,
        "sonic_hand": sonic_hand,
        "smpl_joints": smpl_joints,
        "first_tick": first_tick,
        "last_tick": last_tick,
        "source_indices": source_indices,
    }


def _plot_sync_joint_states(
    output_path: Path,
    time_s: np.ndarray,
    reference: np.ndarray,
    sonic: np.ndarray,
    mse_deg2: np.ndarray,
) -> None:
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(len(G1_HINGE_JOINTS), 1, figsize=(16, 52), sharex=True)
    for joint_index, name in enumerate(G1_HINGE_JOINTS):
        axis = axes[joint_index]
        axis.plot(time_s, np.rad2deg(reference[:, joint_index]), label="885", linewidth=1.0)
        axis.plot(time_s, np.rad2deg(sonic[:, joint_index]), label="SONIC", linewidth=1.0)
        axis.set_title(f"{name}  MSE={mse_deg2[joint_index]:.2f} deg²", fontsize=8)
        axis.grid(True, alpha=0.3)
    axes[0].legend(loc="best", fontsize=8)
    figure.supxlabel("Time (s)")
    figure.supylabel("Motor position (degrees)")
    figure.suptitle("885 and SONIC G1 motor states")
    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def replay_sync(args: argparse.Namespace) -> None:
    """885 MCAP cameras + recorded G1/SMPL beside SONIC MuJoCo G1."""
    episode = Path(args.data_885).expanduser().resolve()
    frames, info, text = load_episode(episode)
    validate_episode(frames, info, require_camera=False)
    rollout = load_sonic_comparison_rollout(
        args.sonic_data, episode_idx=int(args.sonic_episode_idx or 0)
    )
    bundle = _aligned_sonic_bundle(frames, rollout, args, episode.name)
    time_s = bundle["time_s"]
    sonic_qpos = bundle["sonic_qpos"]
    sonic_hand = bundle["sonic_hand"]
    smpl_joints = bundle["smpl_joints"]
    first_tick = bundle["first_tick"]
    last_tick = bundle["last_tick"]
    source_indices = bundle["source_indices"]
    eef = str(rollout["eef"] or info.get("eef") or "brainco").strip().lower() or "brainco"
    prompt = episode_prompt(text)
    duration = float(time_s[last_tick] - time_s[first_tick])
    model_path = resolve_mujoco_model_for_eef(args.mujoco_model, eef)
    print("[Replay] Space: play/pause, Left/Right: step, Q: quit")
    preview = ReplayPreview(args.preview_backend, quiet=True)
    from tqdm import tqdm

    total_frames = last_tick - first_tick + 1
    progress = tqdm(total=total_frames, desc="[Replay] 回放", unit="帧")
    viewer = None
    completed = False
    try:
        viewer = G1MujocoReplay(model_path, offscreen=True, comparison=True, quiet=True)
        index = first_tick
        paused = True
        deadline_start = time.monotonic()
        start_time = time_s[index]
        last_visual = None
        last_source = None
        while True:
            now = time.monotonic()
            if not paused:
                playback_time = start_time + (now - deadline_start) * args.speed
                index = min(int(np.searchsorted(time_s, playback_time, side="right")) - 1, last_tick)
            visual = (index, paused)
            display = None
            if visual != last_visual:
                progress_frame = index - first_tick + 1
                if progress_frame != progress.n:
                    progress.n = progress_frame
                    progress.refresh()
                source_index = int(source_indices[index])
                frame = frames[source_index]
                hand_885 = select_hand_cmd(frame, args.g1_mode)
                if source_index != last_source:
                    command_mujoco_frame(viewer, frame, args.g1_mode)
                    if args.print_hands:
                        print_hand_values(source_index, frame)
                    last_source = source_index
                viewer.command_sonic(
                    sonic_qpos[index], sonic_hand[index], smpl_joints=smpl_joints[index]
                )
                display = render_frame(
                    frame, episode.name, source_index, len(frames), visual[1], args.preview_scale,
                    float(time_s[index] - time_s[first_tick]), duration, args.speed,
                    mujoco_replay=viewer, prompt=prompt,
                    hand_885=hand_885, hand_sonic=sonic_hand[index], eef=eef,
                )
                last_visual = visual
            action = preview.show(display, wait_ms=8) or poll_console_action()
            if action == "quit":
                completed = True
                break
            if action in {"left", "right"}:
                index = int(np.clip(index + (-1 if action == "left" else 1), first_tick, last_tick))
                paused = True
            elif action == "pause":
                paused = not paused
            elif action == "resume":
                paused = False
            elif action == "pause-only":
                paused = True
            elif not paused and index == last_tick:
                if args.loop:
                    index = first_tick
                else:
                    completed = True
                    break
            else:
                continue
            start_time = time_s[index]
            deadline_start = time.monotonic()
    finally:
        preview.close()
        progress.close()
        if viewer is not None:
            viewer.close()
    if completed:
        selected_ticks = slice(first_tick, last_tick + 1)
        source_qpos = np.stack(
            [select_control(frames[int(source_index)], args.g1_mode)[0] for source_index in source_indices]
        )
        reference_state = source_qpos[selected_ticks, :G1_QPOS_SIZE].copy()
        sonic_state = sonic_qpos[selected_ticks, :G1_QPOS_SIZE].copy()
        quaternion_dot = np.sum(reference_state[:, 3:7] * sonic_state[:, 3:7], axis=1)
        sonic_state[quaternion_dot < 0.0, 3:7] *= -1.0
        state_error = sonic_state - reference_state
        state_mse = np.mean(np.square(state_error), axis=0)
        overall_mse = float(np.mean(state_mse))
        joint_mse_deg2 = np.mean(
            np.square(np.rad2deg(state_error[:, 7:G1_QPOS_SIZE])), axis=0
        )
        requested_log_path = getattr(args, "log", None)
        log_path = Path(requested_log_path) if requested_log_path is not None else Path("logs") / f"{episode.stem}_sync.png"
        if log_path.suffix.lower() != ".png":
            log_path = log_path.with_suffix(".png")
        _plot_sync_joint_states(
            log_path,
            time_s[selected_ticks] - time_s[first_tick],
            reference_state[:, 7:G1_QPOS_SIZE],
            sonic_state[:, 7:G1_QPOS_SIZE],
            joint_mse_deg2,
        )
        print(f"[Replay] 数据转换误差：MSE = {overall_mse:.4f}")
        print(f"[Replay] 关节状态曲线已保存至：{log_path}")


def replay_sonic(args: argparse.Namespace) -> None:
    """SONIC MuJoCo G1 + SMPL; optional 885 MCAP or Unitree LeRobot cameras."""
    from utils.lerobot_cameras import resolve_unitree_cameras

    rollout = load_sonic_comparison_rollout(
        args.sonic_data, episode_idx=int(args.sonic_episode_idx or 0)
    )
    mcap_path = Path(args.data_885).expanduser().resolve() if args.data_885 is not None else None
    use_mcap = mcap_path is not None and mcap_path.is_file()
    unitree_cameras = None
    if use_mcap:
        frames, info, text = load_episode(mcap_path)
        validate_episode(frames, info, require_camera=False)
        episode_name = mcap_path.name
        bundle = _aligned_sonic_bundle(frames, rollout, args, episode_name)
        eef = str(rollout["eef"] or info.get("eef") or "brainco").strip().lower() or "brainco"
        prompt = episode_prompt(text)
        hand_title = "885 hand"
        robot_label = None
        total_source = len(frames)
        print(f"[Replay] sonic | {episode_name} | 885 cameras + SONIC G1/SMPL")
    else:
        if args.data_885 is not None and mcap_path is not None and not mcap_path.is_file():
            print(f"[Replay] --885-data not found ({mcap_path}); trying Unitree camera source")
        frames = [{}]
        episode_name = Path(args.sonic_data).expanduser().resolve().name
        bundle = _sonic_standalone_bundle(rollout, args, episode_name)
        eef = str(rollout["eef"] or "brainco").strip().lower() or "brainco"
        prompt = ""
        hand_title = "SONIC hand"
        robot_label = "SONIC G1 + SMPL"
        total_source = int(np.max(bundle["source_indices"])) + 1 if len(bundle["source_indices"]) else len(bundle["time_s"])
        camera_data = getattr(args, "camera_data", None)
        try:
            unitree_cameras = resolve_unitree_cameras(
                Path(args.sonic_data),
                episode_idx=int(args.sonic_episode_idx or 0),
                camera_data=camera_data,
            )
        except (OSError, ValueError, KeyError, ImportError) as exc:
            print(f"[Replay] Unitree cameras unavailable: {exc}")
            unitree_cameras = None
        if unitree_cameras is not None:
            total_source = max(total_source, unitree_cameras.length)
            print(
                f"[Replay] sonic | {episode_name} | Unitree 4 cameras + SONIC G1/SMPL "
                f"(source ep {unitree_cameras.source_episode_index})"
            )
        else:
            print(f"[Replay] sonic | {episode_name} | SONIC-only G1 + SMPL (no cameras)")

    time_s = bundle["time_s"]
    sonic_qpos = bundle["sonic_qpos"]
    sonic_hand = bundle["sonic_hand"]
    smpl_joints = bundle["smpl_joints"]
    first_tick = bundle["first_tick"]
    last_tick = bundle["last_tick"]
    source_indices = bundle["source_indices"]
    duration = float(time_s[last_tick] - time_s[first_tick])
    model_path = resolve_mujoco_model_for_eef(args.mujoco_model, eef)
    if model_path != str(Path(args.mujoco_model).expanduser()):
        print(f"[Replay] using Brainco hand model: {model_path}")
    print(
        f"[Replay] ticks={first_tick}-{last_tick} ({last_tick - first_tick + 1} @50Hz) | "
        f"eef={eef}"
    )
    print("[Replay] Space: play/pause, Left/Right: step, Q: quit")
    preview = ReplayPreview(args.preview_backend)
    viewer = None
    try:
        viewer = G1MujocoReplay(model_path, offscreen=True, comparison=False)
        index = first_tick
        paused = True
        deadline_start = time.monotonic()
        start_time = time_s[index]
        last_visual = None
        while True:
            now = time.monotonic()
            if not paused:
                playback_time = start_time + (now - deadline_start) * args.speed
                index = min(int(np.searchsorted(time_s, playback_time, side="right")) - 1, last_tick)
            visual = (index, paused)
            display = None
            if visual != last_visual:
                source_index = int(source_indices[index])
                frame = frames[source_index] if use_mcap else {}
                command_sonic_mujoco(viewer, sonic_qpos[index], sonic_hand[index], smpl_joints[index])
                if args.print_hands and use_mcap:
                    print_hand_values(source_index, frame)
                tiles = unitree_cameras.tiles_at(source_index) if unitree_cameras is not None else None
                display = render_frame(
                    frame,
                    episode_name,
                    source_index if (use_mcap or tiles is not None) else index,
                    total_source,
                    visual[1],
                    args.preview_scale,
                    float(time_s[index] - time_s[first_tick]),
                    duration,
                    args.speed,
                    mujoco_replay=viewer,
                    prompt=prompt,
                    hand_885=sonic_hand[index],
                    eef=eef,
                    hand_title=hand_title,
                    robot_label=robot_label,
                    camera_tiles=tiles,
                )
                last_visual = visual
            action = preview.show(display, wait_ms=8) or poll_console_action()
            if action == "quit":
                return
            if action in {"left", "right"}:
                index = int(np.clip(index + (-1 if action == "left" else 1), first_tick, last_tick))
                paused = True
            elif action == "pause":
                paused = not paused
            elif action == "resume":
                paused = False
            elif action == "pause-only":
                paused = True
            elif not paused and index == last_tick:
                paused = True if not args.loop else False
                if args.loop:
                    index = first_tick
            else:
                continue
            start_time = time_s[index]
            deadline_start = time.monotonic()
    finally:
        preview.close()
        if viewer is not None:
            viewer.close()
        if unitree_cameras is not None:
            unitree_cameras.close()


def replay(args: argparse.Namespace) -> None:
    """885 MCAP cameras + recorded G1 + 885 SMPL skeleton."""
    episode_paths = discover_episode_paths(Path(args.data_885))
    current_episode = Path(args.data_885).expanduser().resolve()
    if current_episode not in episode_paths:
        raise SystemExit(f"MCAP episode not found in directory list: {current_episode}")

    frames, info, text, stats = load_validated_episode(current_episode)
    print_episode_header(current_episode, frames, info, text, stats, args)

    if args.validate_only:
        validate_all_frames(frames)
        return

    preview = None
    if not args.no_video:
        try:
            preview = ReplayPreview(args.preview_backend)
        except PreviewError as exc:
            raise SystemExit(f"[Replay] preview unavailable: {exc}") from exc

    if args.motion_mode:
        raise SystemExit("[Replay] this G1 visual replay does not publish real-robot commands")

    eef = str(info.get("eef") or "brainco").strip().lower() or "brainco"
    model_path = resolve_mujoco_model_for_eef(args.mujoco_model, eef)
    if model_path != str(Path(args.mujoco_model).expanduser()):
        print(f"[Replay] using Brainco hand model: {model_path}")
    try:
        mujoco_replay = G1MujocoReplay(model_path, offscreen=preview is not None)
    except MujocoReplayError as exc:
        raise SystemExit(f"[MuJoCo] unavailable: {exc}") from exc

    paused = True
    if preview is not None and mujoco_replay.renderer is not None:
        print("[Replay] 885 | 左四路相机，右 MuJoCo（G1 29DoF + 885 SMPL skeleton）")
    if not args.print_hands:
        print("[Replay] hand logs off (pass --print-hands to print per-frame hand_state/hand_cmd)")
    print("[Replay] Space: play/pause, left/right: previous/next MCAP, Q: quit")
    print("[Replay] START PAUSED — press Space in the preview window to play")
    print("[Replay] terminal controls: start, pause, prev, next, quit")

    try:
        first_loaded = True
        while True:
            if not first_loaded:
                frames, info, text, stats = load_validated_episode(current_episode)
                print_episode_header(current_episode, frames, info, text, stats, args)
            first_loaded = False

            range_start, end = episode_frame_bounds(frames, args, current_episode.name)
            index = range_start
            fallback_hz = float(args.hz or stats["metadata_hz"])
            timing = args.timing
            if timing == "recorded" and not stats["valid_timing"]:
                print("[Replay] recorded timestamps are unavailable; falling back to fixed timing")
                timing = "fixed"
            first_timestamp = frame_timestamp_ns(frames[range_start])
            final_timestamp = frame_timestamp_ns(frames[end - 1])
            selected_duration = (
                (final_timestamp - first_timestamp) / 1e9
                if first_timestamp is not None
                and final_timestamp is not None
                and final_timestamp >= first_timestamp
                else (end - range_start - 1) / fallback_hz
            )

            next_deadline = time.monotonic()
            switch_to_episode: Path | None = None
            last_visual: tuple[int, bool] | None = None
            last_display: np.ndarray | None = None
            prompt = episode_prompt(text)
            while True:
                console_action = poll_console_action()
                if console_action == "quit":
                    print("[Replay] QUIT requested from terminal")
                    return
                if console_action in {"left", "right"}:
                    step = -1 if console_action == "left" else 1
                    target = next_episode_path(episode_paths, current_episode, step, args.loop)
                    if target is None:
                        print("[Replay] no more MCAP episode")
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

                visual_key = (index, paused)
                dirty = visual_key != last_visual
                if dirty:
                    frame = frames[index]
                    if args.print_hands:
                        print_hand_values(index, frame)
                    command_mujoco_frame(mujoco_replay, frame, args.g1_mode)
                    if not mujoco_replay.is_running():
                        print("[Replay] MuJoCo window closed")
                        return
                    if preview is not None:
                        current_timestamp = frame_timestamp_ns(frame)
                        last_display = render_frame(
                            frame,
                            current_episode.name,
                            index,
                            len(frames),
                            paused,
                            args.preview_scale,
                            (
                                (current_timestamp - first_timestamp) / 1e9
                                if current_timestamp is not None and first_timestamp is not None
                                else (index - range_start) / fallback_hz
                            ),
                            selected_duration,
                            args.speed,
                            mujoco_replay=mujoco_replay,
                            prompt=prompt,
                            hand_885=select_hand_cmd(frame, args.g1_mode),
                            eef=str(info.get("eef") or "brainco"),
                        )
                    last_visual = visual_key

                action = None
                if preview is not None:
                    action = preview.show(last_display if dirty else None, wait_ms=15 if paused else 1)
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
                    target = next_episode_path(episode_paths, current_episode, step, args.loop)
                    if target is None:
                        print("[Replay] no more MCAP episode")
                        paused = True
                        continue
                    switch_to_episode = target
                    break
                if paused:
                    if preview is None:
                        time.sleep(0.02)
                    continue

                interval = playback_interval(frames, index, timing, fallback_hz) / args.speed
                next_deadline += interval
                index += 1
                now = time.monotonic()
                while index < end and next_deadline < now:
                    interval = playback_interval(frames, index, timing, fallback_hz) / args.speed
                    next_deadline += interval
                    index += 1
                if index >= end:
                    target = next_episode_path(episode_paths, current_episode, 1, args.loop)
                    if target is None:
                        print("[Replay] finished")
                        return
                    switch_to_episode = target
                    print(f"[Replay] next MCAP: {switch_to_episode.name}")
                    break
                remaining = next_deadline - time.monotonic()
                if remaining > 0:
                    time.sleep(remaining)

            if switch_to_episode is not None:
                current_episode = switch_to_episode
                continue
    finally:
        if preview is not None:
            preview.close()
        if not args.loop and mujoco_replay.viewer is not None:
            print("[MuJoCo] viewer process exiting")
            sys.stdout.flush()
            sys.stderr.flush()
            os._exit(0)
        mujoco_replay.close()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--replay",
        choices=("885", "sonic", "sync"),
        required=True,
        help="885: MCAP G1+885 SMPL; sonic: SONIC G1+SONIC SMPL; sync: 885 and SONIC side-by-side",
    )
    parser.add_argument(
        "--885-data",
        dest="data_885",
        type=Path,
        default=None,
        help="885/505 MCAP path (required for 885/sync; optional for sonic cameras)",
    )
    parser.add_argument(
        "--sonic-data",
        dest="sonic_data",
        type=Path,
        default=None,
        help="LeRobot v3 SONIC dataset directory (required for sonic/sync; sonic may omit --885-data)",
    )
    parser.add_argument(
        "--sonic-episode-idx",
        type=int,
        default=0,
        help="Episode index inside --sonic-data (default: 0)",
    )
    parser.add_argument(
        "--camera-data",
        type=Path,
        default=None,
        help="Unitree LeRobot v3 dataset root for 4 camera videos "
        "(optional; defaults to meta/camera_source.json from convert)",
    )
    parser.add_argument(
        "--g1-mode",
        choices=["action", "state"],
        default="state",
        help="G1 qpos source in 885/sync left panel (default: state)",
    )
    parser.add_argument(
        "--timing",
        choices=["recorded", "fixed"],
        default="recorded",
        help="Use per-frame MCAP timestamps (default) or a fixed --hz",
    )
    parser.add_argument(
        "--hz",
        type=float,
        default=None,
        help="Fixed/fallback sample frequency (default: MCAP metadata, usually 30 Hz)",
    )
    parser.add_argument("--speed", type=float, default=1.0, help="Playback speed multiplier")
    parser.add_argument("--loop", action="store_true")
    parser.add_argument(
        "--log",
        type=Path,
        default=None,
        help="Save the sync joint-state plot here (default: logs/<episode>_sync.png)",
    )
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument("--end-frame", type=int, default=-1, help="Inclusive final frame; -1 means final MCAP frame")
    parser.add_argument("--no-video", action="store_true", help="Validate/play without a preview window (885 only)")
    parser.add_argument(
        "--print-hands",
        action="store_true",
        help="Print hand_state/hand_cmd on each newly displayed frame",
    )
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Decode and validate color_0, print statistics, then exit (885 only)",
    )
    parser.add_argument(
        "--preview-backend",
        choices=["auto", "opencv", "matplotlib"],
        default="auto",
        help="Preview GUI backend; auto falls back to Matplotlib when OpenCV is headless",
    )
    parser.add_argument("--preview-scale", type=float, default=0.75)
    parser.add_argument(
        "--mujoco-model",
        default=str(DEFAULT_MUJOCO_MODEL),
        help="MuJoCo XML/URDF (default: assets/g1/g1_mocap_29dof.xml)",
    )
    parser.add_argument("--motion-mode", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--no-robot", "--no_robot", dest="no_robot", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--confirm", default="", help=argparse.SUPPRESS)
    parser.add_argument("--net", default="enp49s0", help=argparse.SUPPRESS)
    parser.add_argument("--head-pose-file", default="", help=argparse.SUPPRESS)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.speed <= 0.0:
        raise SystemExit("--speed must be > 0")
    if args.hz is not None and args.hz <= 0.0:
        raise SystemExit("--hz must be > 0")
    if args.preview_scale <= 0.0:
        raise SystemExit("--preview-scale must be > 0")
    if args.replay in {"sonic", "sync"}:
        if args.sonic_data is None:
            raise SystemExit(f"--replay {args.replay} requires --sonic-data")
        if args.replay == "sync":
            if args.data_885 is None:
                args.data_885 = DEFAULT_EPISODE
            args.data_885 = Path(args.data_885)
            if not args.data_885.is_file():
                raise SystemExit(
                    f"--replay sync requires a readable --885-data MCAP (got {args.data_885})"
                )
        elif args.data_885 is not None:
            args.data_885 = Path(args.data_885)
        if args.validate_only or args.no_video or args.motion_mode or args.timing == "fixed" or args.hz is not None:
            raise SystemExit(f"--replay {args.replay} uses the SONIC timeline and requires visual playback")
        try:
            if args.replay == "sonic":
                replay_sonic(args)
            else:
                replay_sync(args)
        except (OSError, ValueError, KeyError, PreviewError, MujocoReplayError) as exc:
            raise SystemExit(f"[Replay] {exc}") from exc
        return
    if args.data_885 is None:
        args.data_885 = DEFAULT_EPISODE
    args.data_885 = Path(args.data_885)
    if args.validate_only and args.no_video is False:
        pass
    replay(args)


if __name__ == "__main__":
    main()
