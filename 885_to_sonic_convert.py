#!/usr/bin/env python3
"""Convert 505/885 SMPL MCAPs into a LeRobot v3.0 SONIC dataset.

Writes ``action.motion_token[64]``, ``teleop.*_hand_joints[6]``,
``observation.robot_qpos[36]``, and MCAP ``source_*`` alignment metadata.
"""

from __future__ import annotations

import argparse
import os
import sys
import zipfile
from collections import deque
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

_REPO_ROOT = Path(__file__).resolve().parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from replay import (
    DEFAULT_EPISODE, G1_HINGE_JOINTS, PROJECT_ROOT, SMPL_PARENTS,
    frame_timestamp_ns, load_episode, select_smpl_axis,
)

SONIC_ROOT = PROJECT_ROOT.parent / "GR00T-WholeBodyControl"
WORKSPACE_SAMPLE = PROJECT_ROOT.parent.parent / "datasets/data_convert/data/episode_0000.mcap"
CONTROL_HZ = 50
FUTURE_FRAMES = 10
MAX_INTERPOLATION_GAP_S = 0.25
WRIST_INDICES = [23, 24, 25, 26, 27, 28]
Y_TO_Z = Rotation.from_rotvec([np.pi / 2, 0, 0])
SMPL_BASE = Rotation.from_quat([0.5, 0.5, 0.5, 0.5])

# SONIC policy_parameters.hpp (mujoco_to_isaaclab). Gather motor-order
# values with these indices to build an IsaacLab-order policy input.
MOTOR_INDICES_IN_ISAAC_ORDER = np.array([
    0, 6, 12, 1, 7, 13, 2, 8, 14, 3, 9, 15, 22, 4, 10,
    16, 23, 5, 11, 17, 24, 18, 25, 19, 26, 20, 27, 21, 28,
])
ISAAC_INDICES_IN_MOTOR_ORDER = np.argsort(MOTOR_INDICES_IN_ISAAC_ORDER)

DEFAULT_ANGLES = np.array([
    -0.312, 0, 0, 0.669, -0.363, 0,
    -0.312, 0, 0, 0.669, -0.363, 0,
    0, 0, 0,
    0.2, 0.2, 0, 0.6, 0, 0, 0,
    0.2, -0.2, 0, 0.6, 0, 0, 0,
])
MOTOR_TYPE = np.array([0, 0, 1, 0, 2, 2] * 2 + [1, 2, 2] + [2, 2, 2, 2, 2, 3, 3] * 2)
ARMATURE = np.array([0.025101925, 0.010177520, 0.003609725, 0.00425])[MOTOR_TYPE]
EFFORT = np.array([139., 88., 25., 5.])[MOTOR_TYPE]
STIFFNESS = ARMATURE * (20 * np.pi) ** 2
ACTION_SCALE = 0.25 * EFFORT / STIFFNESS
KP = STIFFNESS.copy()
KD = 4 * ARMATURE * (20 * np.pi)
KP[[4, 5, 10, 11, 13, 14]] *= 2
KD[[4, 5, 10, 11, 13, 14]] *= 2

POSE_FIELDS = ("smpl_joints", "smpl_pose", "body_quat_w", "joint_pos", "joint_vel", "frame_index")
POSE_SHAPES = ((24, 3), (21, 3), (4,), (29,), (29,), ())
TIMELINE_FIELDS = ("time_s", "frame_index", "source_time_s", "source_frame_index", "source_sample_time_ns")
# SMPL wrist and thumb output indices. Each thumb follows its wrist's xyz offset.
SMPL_WRIST_JOINTS = (20, 21)
SMPL_WRIST_FOLLOWERS = (22, 23)
# 885 wrist_q_ref is Lr,Lp,Ly,Rr,Rp,Ry. IsaacLab joint_pos[23:29] is Lr,Rr,Lp,Rp,Ly,Ry.
WRIST_REF_TO_ISAAC = (0, 3, 1, 4, 2, 5)


def sonic_rest_joints(sonic_root: Path) -> np.ndarray:
    path = sonic_root / "gear_sonic/data/human/human_joints_info.pkl"
    # The upstream PyTorch ZIP stores the contiguous float32 J[55,3] in data/0.
    # Read only that storage instead of deserializing pickle or requiring Torch for FK.
    with zipfile.ZipFile(path) as archive:
        joints = np.frombuffer(archive.read("smpl_joints_info/data/0"), dtype="<f4").reshape(55, 3)
    return joints[[*range(22), 39, 54]].astype(float)


def sonic_wrist_positions(pose: np.ndarray) -> np.ndarray:
    elbows = Rotation.from_rotvec(pose[:, [17, 18]].reshape(-1, 3))
    twists = elbows.as_quat()
    twists[:, [0, 2]] = 0
    singular = np.linalg.norm(twists, axis=1) < 1e-8
    twists[singular] = [0, 0, 0, 1]
    swing_euler = (Rotation.from_quat(twists).inv() * elbows).as_euler("XYZ").reshape(-1, 2, 3)
    wrist_euler = Rotation.from_rotvec(pose[:, [19, 20]].reshape(-1, 3)).as_euler("XYZ").reshape(-1, 2, 3)
    angles = wrist_euler.copy()
    angles[:, :, [0, 2]] += swing_euler[:, :, [0, 2]]
    angles[:, 1, :2] *= -1
    joint_pos = np.zeros((len(pose), 29), dtype=np.float32)
    joint_pos[:, WRIST_INDICES] = angles.transpose(0, 2, 1).reshape(-1, 6)
    return joint_pos


def _as_optional_vector(frame: dict, *keys: str, size: int) -> np.ndarray | None:
    actions = frame.get("actions", frame)
    states = frame.get("states", {})
    sources = (actions, states, frame) if isinstance(actions, dict) else (states, frame)
    for source in sources:
        if not isinstance(source, dict):
            continue
        for key in keys:
            values = np.asarray(source.get(key, []), dtype=float).reshape(-1)
            if values.size >= size and np.all(np.isfinite(values[:size])):
                return values[:size].astype(float)
    return None


def resample_hold(source_time: np.ndarray, values: np.ndarray, query_time: np.ndarray) -> np.ndarray:
    """Nearest-previous (hold) resampling used for robot_q / wrist_q_ref."""
    if len(values) == 1:
        return np.repeat(values[:1], len(query_time), axis=0)
    previous = np.clip(np.searchsorted(source_time, query_time, side="right") - 1, 0, len(values) - 1)
    return values[previous]


def repair_degenerate_base_height(
    robot_q: np.ndarray,
    sonic_root: Path,
    *,
    clearance: float = 0.02,
    z_abs_tol: float = 1e-3,
) -> np.ndarray:
    """Restore floating-base Z when the source trajectory zeros world height.

    Some Unitree HF exports keep planar odometry (x/y/yaw) but force ``qpos[2]=0``.
    Starting MuJoCo from z=0 puts the pelvis on the ground plane (feet underground)
    and the offline SONIC rollout then drifts meters upward. Use G1 FK so the lowest
    ankle sits at ``clearance`` above z=0 for every frame.
    """
    import mujoco

    q = np.asarray(robot_q, dtype=float)
    if q.ndim != 2 or q.shape[1] < 36:
        raise ValueError(f"robot_q must be [N,>=36], got {q.shape}")
    if float(np.nanmax(np.abs(q[:, 2]))) >= z_abs_tol:
        return q

    scene = sonic_root / "gear_sonic_deploy/g1/scene_29dof.xml"
    model = mujoco.MjModel.from_xml_path(str(scene))
    data = mujoco.MjData(model)
    joint_ids = [model.joint(name).id for name in G1_HINGE_JOINTS]
    qadr = model.jnt_qposadr[joint_ids]
    foot_names = (
        "left_ankle_roll_link",
        "right_ankle_roll_link",
        "left_ankle_pitch_link",
        "right_ankle_pitch_link",
    )
    foot_ids = [model.body(name).id for name in foot_names]

    fixed = q.copy()
    heights = np.empty(len(fixed), dtype=np.float64)
    for index, row in enumerate(fixed):
        data.qpos[:7] = row[:7]
        data.qpos[2] = 0.0
        data.qpos[qadr] = row[7:36]
        mujoco.mj_kinematics(model, data)
        foot_z = data.xpos[foot_ids, 2]
        heights[index] = float(clearance - np.min(foot_z))
        fixed[index, 2] = heights[index]

    print(
        f"[SONIC] repaired degenerate base height z≈0 → "
        f"mean {heights.mean():.3f} m (range {heights.min():.3f}-{heights.max():.3f})",
        flush=True,
    )
    return fixed


def joint_pos_from_wrist_q_ref(wrist_q_ref: np.ndarray) -> np.ndarray:
    """Map 885 GMR wrist_q_ref (Lr,Lp,Ly,Rr,Rp,Ry) into IsaacLab joint_pos wrists."""
    joint_pos = np.zeros((len(wrist_q_ref), 29), dtype=np.float32)
    ref = np.asarray(wrist_q_ref, dtype=np.float32).reshape(-1, 6)
    joint_pos[:, WRIST_INDICES] = ref[:, list(WRIST_REF_TO_ISAAC)]
    return joint_pos


def robot_wrist_local_offsets(
    robot_q: np.ndarray, smpl_joints: np.ndarray, body: Rotation, sonic_root: Path
) -> np.ndarray:
    """Align recorded G1 wrist FK with SMPL wrists in the SMPL root frame."""
    import mujoco

    scene = sonic_root / "gear_sonic_deploy/g1/scene_29dof.xml"
    model = mujoco.MjModel.from_xml_path(str(scene))
    data = mujoco.MjData(model)
    joint_ids = [model.joint(name).id for name in G1_HINGE_JOINTS]
    qadr = model.jnt_qposadr[joint_ids]
    left_id = model.body("left_wrist_yaw_link").id
    right_id = model.body("right_wrist_yaw_link").id
    pelvis_id = model.body("pelvis").id
    offsets = np.zeros((len(robot_q), 2, 3), dtype=np.float64)
    for index, q in enumerate(robot_q):
        data.qpos[:7] = q[:7]
        data.qpos[qadr] = q[7:36]
        mujoco.mj_kinematics(model, data)
        pelvis = data.xpos[pelvis_id]
        wrist_world = data.xpos[[left_id, right_id]]
        wrist_local = body[index].inv().apply(wrist_world - pelvis)
        smpl_local = smpl_joints[index, list(SMPL_WRIST_JOINTS)] - smpl_joints[index, 0]
        offsets[index] = wrist_local - smpl_local
    return offsets


def align_smpl_wrist_positions(joints: np.ndarray, offsets: np.ndarray) -> np.ndarray:
    """Apply root-local xyz offsets to each wrist and its thumb tip."""
    aligned = joints.copy()
    for side, (wrist, follower) in enumerate(zip(SMPL_WRIST_JOINTS, SMPL_WRIST_FOLLOWERS)):
        aligned[:, wrist] += offsets[:, side]
        aligned[:, follower] += offsets[:, side]
    return aligned


def align_smpl_spine_orientation(
    pose: np.ndarray, _body: Rotation, robot_q: np.ndarray, sonic_root: Path
) -> tuple[np.ndarray, float]:
    """Retarget the SMPL spine chain to the measured G1 torso orientation.

    The 885 SMPL rotations describe the tracked person, while the GMR retargeter
    independently produces the actual G1 waist pitch/roll/yaw. The SMPL encoder
    does not receive those G1 waist joints directly. Distribute the orientation
    delta across SMPL spine joints 3, 6, and 9 so its terminal torso frame matches
    G1 FK while keeping SONIC's learned skeletal rest lengths.
    """
    import mujoco

    model = mujoco.MjModel.from_xml_path(
        str(sonic_root / "gear_sonic_deploy/g1/scene_29dof.xml")
    )
    data = mujoco.MjData(model)
    joint_ids = [model.joint(name).id for name in G1_HINGE_JOINTS]
    qadr = model.jnt_qposadr[joint_ids]
    pelvis_id = model.body("pelvis").id
    torso_id = model.body("torso_link").id
    local_pose = pose.reshape(len(pose), 21, 3)
    corrected_pose = np.empty_like(local_pose)
    delta_angles = []
    fractions = {3: 1.0 / 3.0, 6: 2.0 / 3.0, 9: 1.0}
    for frame, q in enumerate(robot_q):
        data.qpos[:7] = q[:7]
        data.qpos[qadr] = q[7:36]
        mujoco.mj_forward(model, data)
        pelvis = Rotation.from_quat(data.xquat[pelvis_id], scalar_first=True)
        torso = Rotation.from_quat(data.xquat[torso_id], scalar_first=True)
        # B maps SONIC SMPL coordinates into the body-root coordinate system.
        local = [Rotation.identity() for _ in range(24)]
        local[1:22] = list(Rotation.from_rotvec(local_pose[frame]))
        target_global = [Rotation.identity() for _ in range(24)]
        target_global[9] = SMPL_BASE.inv() * (pelvis.inv() * torso) * SMPL_BASE
        for joint in range(1, 24):
            parent = SMPL_PARENTS[joint]
            if joint != 9:
                target_global[joint] = target_global[parent] * local[joint]

        original_global = [Rotation.identity() for _ in range(24)]
        for joint in range(1, 24):
            parent = SMPL_PARENTS[joint]
            original_global[joint] = original_global[parent] * local[joint]
        delta = target_global[9] * original_global[9].inv()
        delta_angles.append(delta.magnitude())
        corrected_global = [Rotation.identity() for _ in range(24)]
        for joint in range(1, 24):
            parent = SMPL_PARENTS[joint]
            if joint in fractions:
                corrected_global[joint] = (
                    Rotation.from_rotvec(delta.as_rotvec() * fractions[joint])
                    * original_global[joint]
                )
            else:
                corrected_global[joint] = corrected_global[parent] * local[joint]
            corrected_local = corrected_global[parent].inv() * corrected_global[joint]
            if joint <= 21:
                corrected_pose[frame, joint - 1] = corrected_local.as_rotvec()

    mean_delta_deg = float(np.rad2deg(np.mean(delta_angles)))
    return corrected_pose, mean_delta_deg


def convert_source_arrays(
    poses: list[np.ndarray] | np.ndarray,
    robot_q_source: list[np.ndarray | None],
    wrist_ref_source: list[np.ndarray | None],
    hand_cmd_source: list[np.ndarray | None],
    timestamps: np.ndarray,
    indices: np.ndarray,
    rest: np.ndarray,
    source_hz: float | None,
    *,
    sonic_root: Path | None = None,
    eef: str = "brainco",
    source_name: str = "episode",
    default_source_hz: float = 30.0,
) -> dict[str, np.ndarray]:
    """Convert Y-up SMPL + G1 arrays into the 50 Hz SONIC pose fields used by rollout."""
    timestamps = np.asarray(timestamps, dtype=np.int64).reshape(-1)
    indices = np.asarray(indices, dtype=np.int64).reshape(-1)
    eef = str(eef or "none").strip().lower() or "none"
    n_source = len(poses)
    if n_source == 0:
        raise ValueError(f"{source_name}: empty episode")
    if len(robot_q_source) != n_source or len(wrist_ref_source) != n_source or len(hand_cmd_source) != n_source:
        raise ValueError(f"{source_name}: source arrays must share the same length")
    if len(timestamps) != n_source or len(indices) != n_source:
        raise ValueError(f"{source_name}: timestamps/indices length mismatch")

    if source_hz is None and np.all(timestamps > 0) and n_source > 1 and np.all(np.diff(timestamps) > 0):
        source_time = (timestamps - timestamps[0]) / 1e9
    else:
        hz = source_hz if source_hz is not None else float(default_source_hz)
        if not np.isfinite(hz) or hz <= 0:
            raise ValueError("source frame rate must be positive and finite")
        print(f"[SONIC] {source_name}: using fixed source rate {hz:g} Hz")
        source_time = np.arange(n_source, dtype=np.float64) / hz

    # Round the final time to the closest control tick. Hold the final pose if needed.
    frame_index = np.arange(int(np.floor(source_time[-1] * CONTROL_HZ + 0.5)) + 1, dtype=np.int64)
    time_s = frame_index / CONTROL_HZ
    query_time = np.minimum(time_s, source_time[-1])
    poses = np.asarray(poses, dtype=float)[:, :22]
    if poses.ndim != 3 or poses.shape[1:] != (22, 3):
        raise ValueError(f"{source_name}: poses must be [N,22+,3], got {poses.shape}")
    if len(poses) > 1:
        previous = np.clip(np.searchsorted(source_time, query_time, side="right") - 1, 0, len(poses) - 2)
        gaps = np.diff(source_time)
        hold = (gaps[previous] > MAX_INTERPOLATION_GAP_S) & (query_time < source_time[previous + 1])
        if np.any(hold):
            query_time[hold] = source_time[previous[hold]]
            print(f"[SONIC] {source_name}: hold pose across {np.sum(gaps > MAX_INTERPOLATION_GAP_S)} "
                  f"gap(s) over {MAX_INTERPOLATION_GAP_S:g} s (longest {np.max(gaps):.2f} s)")
        poses = np.stack(
            [Slerp(source_time, Rotation.from_rotvec(joint))(query_time).as_rotvec()
             for joint in poses.transpose(1, 0, 2)],
            axis=1,
        )

    # Equivalent to upstream FK with root at identity, followed by
    # inv(body_quat_w) * (R_root_z * posed_offset + rest_pelvis).
    pose = poses[:, 1:]
    root_z = Y_TO_Z * Rotation.from_rotvec(poses[:, 0])
    body = root_z * SMPL_BASE.inv()
    root = sonic_root or SONIC_ROOT
    if all(value is not None for value in robot_q_source):
        robot_q = resample_hold(
            source_time, np.asarray(robot_q_source, dtype=float), query_time
        )
        pose, mean_spine_delta = align_smpl_spine_orientation(pose, body, robot_q, root)
        print(
            f"[SONIC] {source_name}: aligned SMPL spine orientation to G1 torso FK "
            f"(mean correction {mean_spine_delta:.1f} deg)"
        )
    local_rot = Rotation.from_rotvec(pose.reshape(-1, 3)).as_matrix().reshape(-1, 21, 3, 3)
    points = np.zeros((len(time_s), 24, 3))
    global_rot = np.broadcast_to(np.eye(3), (*points.shape[:2], 3, 3)).copy()
    # The upstream FK sets all finger rotations to identity, so each thumb
    # chain collapses to a single rest offset from its wrist.
    for joint, parent in enumerate(SMPL_PARENTS[1:], start=1):
        offset = rest[joint] - rest[parent]
        points[:, joint] = points[:, parent] + global_rot[:, parent] @ offset
        if joint < 22:
            global_rot[:, joint] = global_rot[:, parent] @ local_rot[:, joint - 1]
    joints = SMPL_BASE.apply(points.reshape(-1, 3)).reshape(points.shape)
    joints += body.inv().apply(rest[0])[:, None, :]

    # Prefer 885 GMR wrist_q_ref (same source as live 885 teleop) over SMPL-euler estimate.
    wrist_ref = resample_hold(source_time, np.stack([
        value if value is not None else np.full(6, np.nan) for value in wrist_ref_source
    ]), query_time)
    has_wrist_ref = np.isfinite(wrist_ref).all(axis=1)
    joint_pos = joint_pos_from_wrist_q_ref(wrist_ref)
    if np.all(has_wrist_ref):
        print(f"[SONIC] {source_name}: joint_pos wrists from GMR wrist_q_ref")
    else:
        joint_pos[~has_wrist_ref] = sonic_wrist_positions(pose[~has_wrist_ref])
        print(f"[SONIC] {source_name}: wrist_q_ref missing on "
              f"{np.count_nonzero(~has_wrist_ref)}/{len(time_s)} ticks; estimated from SMPL")

    # Match SMPL wrists to the recorded G1 wrist positions in root-local xyz.
    if all(value is not None for value in robot_q_source):
        robot_q = resample_hold(source_time, np.asarray(robot_q_source, dtype=float), query_time)
        wrist_offsets = robot_wrist_local_offsets(robot_q, joints, body, root)
        joints = align_smpl_wrist_positions(joints, wrist_offsets)
        mean_offsets = np.linalg.norm(wrist_offsets, axis=2).mean(axis=0)
        print(
            f"[SONIC] {source_name}: aligned root-local SMPL wrist xyz to robot_q FK "
            f"(mean |Δ| L/R {mean_offsets[0]:.3f}/{mean_offsets[1]:.3f} m)"
        )
    else:
        print(f"[SONIC] {source_name}: robot_q_current missing; skip wrist-position alignment")

    if all(value is not None for value in hand_cmd_source):
        hand_cmd = resample_hold(source_time, np.asarray(hand_cmd_source, dtype=float), query_time)
        active = int(np.any(np.abs(hand_cmd) > 1e-6, axis=1).sum())
        print(f"[SONIC] {source_name}: hand_cmd {hand_cmd.shape} "
              f"(eef={eef}, {active}/{len(hand_cmd)} nonzero frames)")
    else:
        hand_cmd = np.zeros((len(time_s), 12), dtype=float)
        print(f"[SONIC] {source_name}: hand_cmd missing; writing zeros (eef={eef})")

    if all(value is not None for value in robot_q_source):
        source_robot_qpos = resample_hold(
            source_time, np.asarray(robot_q_source, dtype=float), query_time
        ).astype(np.float32)
        has_source_robot_qpos = np.asarray(True)
    else:
        source_robot_qpos = np.zeros((len(time_s), 36), dtype=np.float32)
        has_source_robot_qpos = np.asarray(False)

    return {
        "smpl_joints": joints.astype(np.float32),
        "smpl_pose": pose.astype(np.float32),
        "body_quat_w": body.as_quat(scalar_first=True).astype(np.float32),
        "joint_pos": joint_pos,
        "joint_vel": np.zeros_like(joint_pos),
        "hand_cmd": hand_cmd.astype(np.float32),
        "eef": np.asarray(eef),
        "source_robot_qpos": source_robot_qpos,
        "has_source_robot_qpos": has_source_robot_qpos,
        "frame_index": frame_index,
        "time_s": time_s,
        "source_time_s": source_time,
        "source_frame_index": indices,
        "source_sample_time_ns": timestamps,
    }


def convert_episode(
    episode: Path,
    rest: np.ndarray,
    source_hz: float | None,
    sonic_root: Path | None = None,
) -> dict[str, np.ndarray]:
    frames, info, _ = load_episode(episode, include_images=False)
    timestamps = np.array([frame_timestamp_ns(frame) or 0 for frame in frames], dtype=np.int64)
    indices = np.array([int(frame.get("idx", i)) for i, frame in enumerate(frames)], dtype=np.int64)
    poses = []
    robot_q_source = []
    wrist_ref_source = []
    hand_cmd_source = []
    eef = str(info.get("eef") or "none").strip().lower() or "none"
    for index, frame in zip(indices, frames):
        axis = select_smpl_axis(frame)
        if axis.size != 72:
            raise ValueError(f"frame {index} needs 72 finite Y-up axis-angle values")
        poses.append(axis.reshape(24, 3))
        robot_q_source.append(_as_optional_vector(frame, "robot_q_current", size=36))
        wrist_ref_source.append(_as_optional_vector(frame, "wrist_q_ref", "robot_wrist_ref", size=6))
        # Accept any nonempty finite hand_cmd; Brainco is 12D, Dex1 may be shorter.
        hand = None
        actions = frame.get("actions", {})
        if isinstance(actions, dict):
            raw = np.asarray(actions.get("hand_cmd", []), dtype=float).reshape(-1)
            if raw.size > 0 and np.all(np.isfinite(raw)):
                hand = raw
        if hand is None:
            hand_cmd_source.append(None)
        else:
            padded = np.zeros(12, dtype=float)
            padded[: min(12, hand.size)] = hand[: min(12, hand.size)]
            hand_cmd_source.append(padded)

    return convert_source_arrays(
        poses=poses,
        robot_q_source=robot_q_source,
        wrist_ref_source=wrist_ref_source,
        hand_cmd_source=hand_cmd_source,
        timestamps=timestamps,
        indices=indices,
        rest=rest,
        source_hz=source_hz,
        sonic_root=sonic_root,
        eef=eef,
        source_name=episode.name,
        default_source_hz=float(info.get("record_fps") or info.get("frequency_hz") or 30),
    )


def save_lerobot_v3(path: Path, episode_fields: list[dict[str, np.ndarray]], *, eef: str = "brainco") -> Path:
    """Write LeRobot dataset v3.0 (SONIC token + raw 6D hands)."""
    from utils.lerobot_v3_sonic import write_lerobot_v3_dataset

    if not episode_fields:
        raise ValueError("no episodes to write")
    default_eef = str(np.asarray(episode_fields[0].get("eef", eef)).reshape(()).item())
    default_eef = default_eef.strip().lower() if default_eef else eef
    return write_lerobot_v3_dataset(
        path,
        episode_fields,
        fps=CONTROL_HZ,
        eef=default_eef if default_eef not in ("", "none") else eef,
    )


def default_model_dir(sonic_root: Path) -> Path:
    release = sonic_root / "gear_sonic_deploy/policy/release"
    hub_dir = Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface")) / "hub"
    hub_dir = Path(os.environ.get("HF_HUB_CACHE", hub_dir))
    snapshots = hub_dir / "models--nvidia--GEAR-SONIC/snapshots"
    for folder in [release, *sorted(snapshots.glob("*"), reverse=True)]:
        if all((folder / f"model_{part}.onnx").is_file() for part in ("encoder", "decoder")):
            return folder
    return release


def load_model(path: Path, input_size: int | tuple[int, ...], output_size: int):
    import onnxruntime

    if not path.is_file():
        raise FileNotFoundError(f"{path} (set --model-dir to the official SONIC ONNX pair)")
    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = 1
    session = onnxruntime.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    (input_info,), (output_info,) = session.get_inputs(), session.get_outputs()
    accepted_sizes = (input_size,) if isinstance(input_size, int) else input_size
    if input_info.shape not in ([1, size] for size in accepted_sizes) or output_info.shape != [1, output_size]:
        raise ValueError(
            f"{path.name}: expected input [1,{accepted_sizes}] and output [1,{output_size}], "
            f"got {input_info.shape} and {output_info.shape}"
        )
    return session, input_info.name


def infer(model, observation: np.ndarray) -> np.ndarray:
    session, input_name = model
    (result,) = session.run(None, {input_name: observation[None].astype(np.float32)})
    return result[0]


def yaw(rot: Rotation) -> Rotation:
    forward = rot.as_matrix()[..., :, 0]
    return Rotation.from_euler("z", np.arctan2(forward[..., 1], forward[..., 0]))


def rollout_fields(
    pose: dict[str, np.ndarray],
    sonic_root: Path,
    model_dir: Path,
    *,
    encoder_mode: str = "smpl",
) -> dict[str, np.ndarray]:
    import mujoco

    time_s = pose["time_s"]
    count = len(time_s)
    for field, shape in zip(POSE_FIELDS, POSE_SHAPES):
        values = pose[field]
        if values.shape != (count, *shape) or not np.all(np.isfinite(values)):
            raise ValueError(f"invalid {field} in SONIC pose")
    if not count or not np.array_equal(time_s, np.arange(count) / CONTROL_HZ):
        raise ValueError("SONIC pose must have a non-empty 50 Hz time grid")

    # Each ONNX variant has its own encoder width and root-heading convention.
    encoder = load_model(model_dir / "model_encoder.onnx", (1751, 1762), 64)
    encoder_input_size = int(encoder[0].get_inputs()[0].shape[1])
    use_heading_anchor = encoder_input_size == 1751
    encoder_variant = "sonic_v1_1" if use_heading_anchor else "release"
    print(f"[SONIC] Offline policy: {encoder_variant} ({model_dir})")
    decoder = load_model(model_dir / "model_decoder.onnx", 994, 29)
    scene = sonic_root / "gear_sonic_deploy/g1/scene_29dof.xml"
    model = mujoco.MjModel.from_xml_path(str(scene))
    model.opt.timestep = 0.002
    data = mujoco.MjData(model)
    joint_ids = [model.joint(name).id for name in G1_HINGE_JOINTS]
    qadr, dofadr = model.jnt_qposadr[joint_ids], model.jnt_dofadr[joint_ids]
    actuator_ids = np.array([np.flatnonzero(model.actuator_trnid[:, 0] == joint).item() for joint in joint_ids])
    source_robot_qpos = pose.get("source_robot_qpos")
    use_source_initial = (
        bool(np.asarray(pose.get("has_source_robot_qpos", False)).item())
        and source_robot_qpos is not None
        and source_robot_qpos.shape == (count, 36)
        and np.all(np.isfinite(source_robot_qpos))
    )
    if encoder_mode == "g1" and not use_source_initial:
        raise ValueError("G1 encoding requires states.robot_q_current throughout the episode")
    if use_source_initial:
        data.qpos[:7] = source_robot_qpos[0, :7]
        data.qpos[qadr] = source_robot_qpos[0, 7:36]
        if np.linalg.norm(data.qpos[3:7]) < 1e-8:
            raise ValueError("first states.robot_q_current has an invalid root quaternion")
        print("[SONIC] MuJoCo starts from the first recorded robot_q_current frame")
    else:
        data.qpos[qadr] = DEFAULT_ANGLES
    mujoco.mj_forward(model, data)

    root_reference = pose["body_quat_w"]
    if encoder_mode == "g1":
        root_reference = source_robot_qpos[:, 3:7]
        joint_reference = source_robot_qpos[:, 7 + MOTOR_INDICES_IN_ISAAC_ORDER]
        joint_velocity = (
            np.gradient(joint_reference, 1 / CONTROL_HZ, axis=0)
            if count > 1 else np.zeros_like(joint_reference)
        )
    root_ref = Rotation.from_quat(root_reference, scalar_first=True)
    root_initial = Rotation.from_quat(data.qpos[3:7], scalar_first=True)
    root_ref = yaw(root_initial) * yaw(root_ref[0]).inv() * root_ref
    offsets = np.arange(FUTURE_FRAMES) * (5 if encoder_mode == "g1" else 1)
    future = np.minimum(np.arange(count)[:, None] + offsets, count - 1)
    obs = np.zeros(encoder_input_size, dtype=np.float32)
    obs[0] = 0 if encoder_mode == "g1" else 2
    g1_anchor_start = 584 if use_heading_anchor else 601
    token_state = np.empty((count, 64), dtype=np.float32)
    qpos = np.empty((count, 36), dtype=np.float32)
    joint_target = np.empty((count, 29), dtype=np.float32)
    last_action = np.zeros(29)
    isaac_qadr = qadr[MOTOR_INDICES_IN_ISAAC_ORDER]
    isaac_dofadr = dofadr[MOTOR_INDICES_IN_ISAAC_ORDER]
    isaac_default_angles = DEFAULT_ANGLES[MOTOR_INDICES_IN_ISAAC_ORDER]
    history = deque(maxlen=FUTURE_FRAMES)
    substeps = round(1 / (CONTROL_HZ * model.opt.timestep))

    for index, window in enumerate(future):
        base = Rotation.from_quat(data.qpos[3:7], scalar_first=True)
        qpos[index] = np.concatenate((data.qpos[:7], data.qpos[qadr]))
        anchor_base = yaw(base) if use_heading_anchor else base
        anchor = (anchor_base.inv() * root_ref[window]).as_matrix()[:, :, :2].reshape(-1)
        if encoder_mode == "g1":
            # G1 mode uses 10 future frames at stride 5.
            obs[4:294] = joint_reference[window].reshape(-1)
            obs[294:584] = joint_velocity[window].reshape(-1)
            obs[g1_anchor_start:g1_anchor_start + 60] = anchor
        else:
            # Both configs end with 10 frames of joints, root anchors and wrists.
            obs[-840:-120] = pose["smpl_joints"][window].reshape(-1)
            obs[-120:-60] = anchor
            obs[-60:] = pose["joint_pos"][window][:, WRIST_INDICES].reshape(-1)
        token = infer(encoder, obs)
        token_state[index] = token

        sample = (
            data.qvel[3:6].copy(),
            data.qpos[isaac_qadr] - isaac_default_angles,
            data.qvel[isaac_dofadr],
            last_action,
            base.inv().apply([0, 0, -1]),
        )
        if not history:
            history.extend([sample] * (FUTURE_FRAMES - 1))
        history.append(sample)
        observations = [np.concatenate(entries) for entries in zip(*history)]
        last_action = infer(decoder, np.concatenate((token, *observations)))
        if not np.all(np.isfinite(last_action)) or not np.all(np.isfinite(token)):
            raise RuntimeError(f"nonfinite SONIC inference at frame {index}")

        # History uses the raw IsaacLab action. The motors use Unitree order.
        target = DEFAULT_ANGLES + ACTION_SCALE * last_action[ISAAC_INDICES_IN_MOTOR_ORDER]
        joint_target[index] = target
        for _ in range(substeps):
            torque = KP * (target - data.qpos[qadr]) - KD * data.qvel[dofadr]
            data.ctrl[actuator_ids] = torque
            mujoco.mj_step(model, data)
        if not np.all(np.isfinite(data.qpos)) or abs(data.time - (index + 1) / CONTROL_HZ) > 1e-6:
            raise RuntimeError(f"MuJoCo diverged at SONIC frame {index}")

    return {
        "token_state": token_state,
        "robot_qpos": qpos,
        "robot_joint_target": joint_target,
        "encoder_variant": np.asarray(encoder_variant),
    }


def attach_tokens(
    pose: dict[str, np.ndarray],
    sonic_root: Path,
    model_dir: Path | None,
    *,
    encoder_mode: str = "smpl",
) -> dict[str, np.ndarray]:
    model_dir = model_dir or default_model_dir(sonic_root)
    simulation = rollout_fields(pose, sonic_root, model_dir, encoder_mode=encoder_mode)
    return {
        **pose,
        "action.motion_token": simulation["token_state"],
        "robot_qpos": simulation["robot_qpos"],
        "robot_joint_target": simulation["robot_joint_target"],
        "encoder_mode": np.asarray(encoder_mode),
        "encoder_variant": simulation["encoder_variant"],
    }


def convert_with_tokens(
    episode: Path, sonic_root: Path, model_dir: Path | None, source_hz: float | None,
    *, encoder_mode: str = "smpl",
) -> dict[str, np.ndarray]:
    pose = convert_episode(episode, sonic_rest_joints(sonic_root), source_hz, sonic_root=sonic_root)
    return attach_tokens(pose, sonic_root, model_dir, encoder_mode=encoder_mode)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        nargs="+",
        default=None,
        help="885/505 MCAP path(s). Default: data/episode_0000.mcap or workspace sample",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Output LeRobot v3.0 dataset directory",
    )
    parser.add_argument(
        "--format",
        choices=("lerobot_v3",),
        default="lerobot_v3",
        help="Output dataset format (default: lerobot_v3)",
    )
    parser.add_argument("--sonic-root", type=Path, default=SONIC_ROOT, help="GR00T-WholeBodyControl checkout")
    parser.add_argument("--source-hz", type=float, help="Override source timestamps with a fixed frame rate")
    parser.add_argument(
        "--model-dir",
        type=Path,
        help="Folder containing a matched SONIC release or v1.1 encoder/decoder pair",
    )
    parser.add_argument(
        "--encoder-mode",
        choices=("smpl", "g1"),
        default="smpl",
        help="SONIC reference input: SMPL or recorded G1 base and 29 joints",
    )
    args = parser.parse_args()

    try:
        if args.format != "lerobot_v3":
            raise ValueError(f"unsupported --format {args.format!r}; only lerobot_v3 is supported")
        episodes = list(args.input) if args.input else []
        if not episodes:
            sample = next((path for path in (DEFAULT_EPISODE, WORKSPACE_SAMPLE) if path.is_file()), None)
            if sample is None:
                parser.error("default episode_0000.mcap not found. Pass --input PATH.mcap")
            episodes = [sample]
        out = args.output
        if {out.resolve()} & {episode.resolve() for episode in episodes}:
            raise ValueError("output dataset path must differ from input MCAPs")
        batch: list[dict[str, np.ndarray]] = []
        for episode in episodes:
            print(f"[SONIC] Converting {episode} → LeRobot v3", flush=True)
            batch.append(
                convert_with_tokens(
                    episode, args.sonic_root, args.model_dir, args.source_hz,
                    encoder_mode=args.encoder_mode,
                )
            )
        path = save_lerobot_v3(out, batch)
        tokens0 = batch[0]["action.motion_token"]
        print(
            f"[SONIC] {path}: LeRobot v3.0 | episodes={len(batch)} | "
            f"action.motion_token {tokens0.shape} | "
            f"hand=teleop.*_hand_joints[6] (raw, no 2D broadcast)",
            flush=True,
        )
    except (ValueError, OSError, RuntimeError, ImportError, KeyError, zipfile.BadZipFile) as exc:
        parser.exit(1, f"[SONIC] {exc}\n")


if __name__ == "__main__":
    main()
