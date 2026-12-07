#!/usr/bin/env python3
"""Load Unitree / LeRobot v3 episode camera videos for SONIC replay."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

CAMERA_SOURCE_NAME = "camera_source.json"

# Display order matches replay.CAMERA_LABELS.
UNITREE_VIDEO_KEYS = (
    "observation.images.head_stereo_left",
    "observation.images.head_stereo_right",
    "observation.images.wrist_left",
    "observation.images.wrist_right",
)


def write_camera_source(
    output_dir: Path,
    *,
    dataset_dir: Path,
    source_episode_indices: list[int],
    fps: float,
    video_keys: tuple[str, ...] = UNITREE_VIDEO_KEYS,
) -> Path:
    """Persist a pointer from a SONIC dataset back to Unitree camera videos."""
    output_dir = Path(output_dir).expanduser().resolve()
    meta = output_dir / "meta"
    meta.mkdir(parents=True, exist_ok=True)
    payload = {
        "dataset_dir": str(Path(dataset_dir).expanduser().resolve()),
        "fps": float(fps),
        "video_keys": list(video_keys),
        "episodes": [
            {"episode_index": out_idx, "source_episode_index": int(src_idx)}
            for out_idx, src_idx in enumerate(source_episode_indices)
        ],
    }
    path = meta / CAMERA_SOURCE_NAME
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def load_camera_source(sonic_dir: Path) -> dict[str, Any] | None:
    path = Path(sonic_dir).expanduser().resolve() / "meta" / CAMERA_SOURCE_NAME
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


class UnitreeEpisodeCameras:
    """Random-access reader for the four Unitree episode camera streams."""

    def __init__(
        self,
        dataset_dir: Path,
        source_episode_index: int,
        *,
        video_keys: tuple[str, ...] | list[str] = UNITREE_VIDEO_KEYS,
        fps: float | None = None,
    ) -> None:
        import cv2
        import pyarrow.parquet as pq

        self._cv2 = cv2
        self.dataset_dir = Path(dataset_dir).expanduser().resolve()
        info_path = self.dataset_dir / "meta" / "info.json"
        if not info_path.is_file():
            raise FileNotFoundError(info_path)
        info = json.loads(info_path.read_text(encoding="utf-8"))
        self.fps = float(fps if fps is not None else info.get("fps") or 30.0)
        self.video_path_tmpl = str(
            info.get("video_path")
            or "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4"
        )
        self.video_keys = tuple(video_keys)
        episode_files = sorted((self.dataset_dir / "meta" / "episodes").rglob("*.parquet"))
        if not episode_files:
            raise FileNotFoundError(f"{self.dataset_dir}: no meta/episodes/*.parquet")
        episodes = pq.read_table(episode_files[0])
        for path in episode_files[1:]:
            import pyarrow as pa

            episodes = pa.concat_tables([episodes, pq.read_table(path)])

        row = None
        for i in range(episodes.num_rows):
            if int(episodes["episode_index"][i].as_py()) == int(source_episode_index):
                row = i
                break
        if row is None:
            raise ValueError(f"source episode {source_episode_index} not found in {self.dataset_dir}")

        self.source_episode_index = int(source_episode_index)
        self.length = int(episodes["length"][row].as_py())
        self._caps: list[Any] = []
        self._from_timestamp: list[float] = []
        self._last_index = -1
        missing: list[str] = []
        for key in self.video_keys:
            chunk = int(episodes[f"videos/{key}/chunk_index"][row].as_py())
            file_index = int(episodes[f"videos/{key}/file_index"][row].as_py())
            from_ts = float(episodes[f"videos/{key}/from_timestamp"][row].as_py())
            path = self.dataset_dir / self.video_path_tmpl.format(
                video_key=key, chunk_index=chunk, file_index=file_index
            )
            if not path.is_file():
                missing.append(str(path))
                continue
            cap = cv2.VideoCapture(str(path))
            if not cap.isOpened():
                missing.append(str(path))
                continue
            self._caps.append(cap)
            self._from_timestamp.append(from_ts)
        if len(self._caps) != len(self.video_keys):
            self.close()
            raise FileNotFoundError(
                "missing/unreadable camera videos:\n  " + "\n  ".join(missing)
            )
        # Warm the first frame so OpenCV settles codec state.
        self.tiles_at(0)

    def tiles_at(self, source_frame_index: int) -> list[np.ndarray]:
        index = int(np.clip(source_frame_index, 0, max(0, self.length - 1)))
        tiles: list[np.ndarray] = []
        for cap, from_ts in zip(self._caps, self._from_timestamp):
            target_sec = from_ts + index / self.fps
            # Prefer sequential reads; reseek on backward jumps or large gaps.
            need_seek = self._last_index < 0 or index < self._last_index or index > self._last_index + 2
            if need_seek:
                cap.set(self._cv2.CAP_PROP_POS_MSEC, max(0.0, target_sec * 1000.0))
                ok, frame = cap.read()
            else:
                ok, frame = True, None
                for _ in range(index - self._last_index):
                    ok, frame = cap.read()
                    if not ok:
                        break
            if not ok or frame is None:
                # Fallback seek once more.
                cap.set(self._cv2.CAP_PROP_POS_MSEC, max(0.0, target_sec * 1000.0))
                ok, frame = cap.read()
            if not ok or frame is None:
                tiles.append(np.zeros((480, 640, 3), dtype=np.uint8))
            else:
                tiles.append(frame)
        self._last_index = index
        return tiles

    def close(self) -> None:
        for cap in self._caps:
            try:
                cap.release()
            except Exception:
                pass
        self._caps = []

    def __enter__(self) -> "UnitreeEpisodeCameras":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


def resolve_unitree_cameras(
    sonic_dir: Path,
    *,
    episode_idx: int = 0,
    camera_data: Path | None = None,
    source_episode_index: int | None = None,
) -> UnitreeEpisodeCameras | None:
    """Open Unitree cameras for a SONIC dataset episode, if a source is available."""
    sonic_dir = Path(sonic_dir).expanduser().resolve()
    meta = load_camera_source(sonic_dir)
    dataset_dir = Path(camera_data).expanduser().resolve() if camera_data is not None else None
    src_ep = source_episode_index
    fps = None
    video_keys: tuple[str, ...] = UNITREE_VIDEO_KEYS
    if meta is not None:
        if dataset_dir is None:
            dataset_dir = Path(str(meta.get("dataset_dir") or "")).expanduser()
        fps = float(meta.get("fps") or 30.0)
        keys = meta.get("video_keys") or list(UNITREE_VIDEO_KEYS)
        video_keys = tuple(str(k) for k in keys)
        if src_ep is None:
            for row in meta.get("episodes") or []:
                if int(row.get("episode_index", -1)) == int(episode_idx):
                    src_ep = int(row.get("source_episode_index", episode_idx))
                    break
    if dataset_dir is None or not dataset_dir.is_dir():
        return None
    if src_ep is None:
        src_ep = int(episode_idx)
    return UnitreeEpisodeCameras(
        dataset_dir,
        src_ep,
        video_keys=video_keys,
        fps=fps,
    )
