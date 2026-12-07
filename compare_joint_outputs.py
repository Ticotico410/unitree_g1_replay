#!/usr/bin/env python3
"""Compare 885 reference and SONIC MuJoCo wrist/waist joint outputs."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import mujoco
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from replay import G1_HINGE_JOINTS, frame_timestamp_ns, load_episode, select_control


JOINTS = (
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
    "waist_yaw_joint",
    "waist_roll_joint",
    "waist_pitch_joint",
)


def body_pitch(model: mujoco.MjModel, qpos: np.ndarray) -> np.ndarray:
    data = mujoco.MjData(model)
    joint_ids = [model.joint(name).id for name in G1_HINGE_JOINTS]
    qadr = model.jnt_qposadr[joint_ids]
    body_ids = [model.body(name).id for name in ("pelvis", "torso_link")]
    pitch = np.empty((len(qpos), 2))
    for index, frame in enumerate(qpos):
        data.qpos[:7] = frame[:7]
        data.qpos[qadr] = frame[7:36]
        mujoco.mj_kinematics(model, data)
        forward = data.xmat[body_ids].reshape(2, 3, 3)[:, :, 0]
        pitch[index] = np.rad2deg(
            np.arctan2(-forward[:, 2], np.hypot(forward[:, 0], forward[:, 1]))
        )
    return pitch


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode", type=Path, help="Source 885 MCAP")
    parser.add_argument("rollout", type=Path, help="Combined SONIC NPZ")
    parser.add_argument("--output", type=Path, required=True, help="Output path prefix")
    parser.add_argument(
        "--mujoco-model",
        type=Path,
        default=Path(__file__).parent / "assets/g1/g1_mocap_29dof.xml",
    )
    args = parser.parse_args()

    frames, _, _ = load_episode(args.episode, include_images=False)
    with np.load(args.rollout, allow_pickle=False) as archive:
        time_s = archive["time_s"]
        source_time = archive["source_time_s"]
        sonic_q = archive["robot_qpos"]
        source_indices = archive["source_frame_index"]
        source_timestamps = archive["source_sample_time_ns"]
        encoder_mode = archive["encoder_mode"].item() if "encoder_mode" in archive else "smpl"
        joint_target = archive["robot_joint_target"] if "robot_joint_target" in archive else None
    frame_indices = np.array([int(frame.get("idx", i)) for i, frame in enumerate(frames)])
    frame_timestamps = np.array([frame_timestamp_ns(frame) or 0 for frame in frames])
    if not np.array_equal(source_indices, frame_indices) or not np.array_equal(source_timestamps, frame_timestamps):
        raise ValueError("rollout does not match the input MCAP")
    if source_time.shape != (len(frames),) or time_s.ndim != 1 or not time_s.size:
        raise ValueError("invalid timeline in rollout")
    # Match the visual comparison: display the last MCAP frame at or before each 50 Hz tick.
    held = np.clip(np.searchsorted(source_time, time_s, side="right") - 1, 0, len(frames) - 1)
    held[-1] = len(frames) - 1
    source_q = np.asarray([select_control(frame, "state")[0] for frame in frames])[held]
    if source_q.shape != sonic_q.shape or source_q.shape != (len(time_s), 36):
        raise ValueError("source_robot_qpos and robot_qpos must both have shape [N,36]")
    if not np.isfinite(source_q).all() or not np.isfinite(sonic_q).all():
        raise ValueError("robot qpos arrays contain non-finite values")

    model = mujoco.MjModel.from_xml_path(str(args.mujoco_model))
    source_base_pitch, source_torso_pitch = body_pitch(model, source_q).T
    sonic_base_pitch, sonic_torso_pitch = body_pitch(model, sonic_q).T
    names = list(G1_HINGE_JOINTS)
    joint_indices = np.array([names.index(name) for name in JOINTS])
    source_joint_q = source_q[:, 7 + joint_indices]
    sonic_joint_q = sonic_q[:, 7 + joint_indices]
    target_fields = {}
    if joint_target is not None:
        target_fields = {
            "sonic_wrist_target": joint_target[:, joint_indices[:6]],
            "sonic_waist_target": joint_target[:, joint_indices[6:]],
        }
    output = args.output.with_suffix("")
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output.with_suffix(".npz"),
        encoder_mode=encoder_mode,
        wrist_joint_names=JOINTS[:6],
        waist_joint_names=JOINTS[6:],
        time_s=time_s,
        source_robot_qpos=source_q,
        sonic_robot_qpos=sonic_q,
        source_wrist=source_joint_q[:, :6],
        sonic_wrist=sonic_joint_q[:, :6],
        source_waist=source_joint_q[:, 6:],
        sonic_waist=sonic_joint_q[:, 6:],
        source_base_pitch_deg=source_base_pitch,
        sonic_base_pitch_deg=sonic_base_pitch,
        source_torso_pitch_deg=source_torso_pitch,
        sonic_torso_pitch_deg=sonic_torso_pitch,
        **target_fields,
    )

    fig, axes = plt.subplots(2, 2, figsize=(15, 9), sharex=True)
    axes[0, 0].plot(time_s, source_base_pitch, label="885 base")
    axes[0, 0].plot(time_s, sonic_base_pitch, label="SONIC base")
    axes[0, 0].plot(time_s, source_torso_pitch, label="885 torso")
    axes[0, 0].plot(time_s, sonic_torso_pitch, label="SONIC torso")
    axes[0, 0].set_title("Base and torso pitch (forward positive)")
    axes[0, 0].legend()

    for column, start in enumerate((0, 3)):
        axis = axes[0, 1] if column == 0 else axes[1, 0]
        for component, label in enumerate(("roll", "pitch", "yaw")):
            index = start + component
            axis.plot(time_s, np.rad2deg(source_joint_q[:, index]), label=f"885 {label}")
            axis.plot(time_s, np.rad2deg(sonic_joint_q[:, index]), "--", label=f"SONIC {label}")
        axis.set_title("Left wrist" if column == 0 else "Right wrist")
        axis.legend(ncol=2, fontsize=8)

    for component, label in enumerate(("yaw", "roll", "pitch")):
        index = 6 + component
        axes[1, 1].plot(time_s, np.rad2deg(source_joint_q[:, index]), label=f"885 {label}")
        axes[1, 1].plot(time_s, np.rad2deg(sonic_joint_q[:, index]), "--", label=f"SONIC {label}")
    if joint_target is not None:
        axes[1, 1].plot(time_s, np.rad2deg(joint_target[:, joint_indices[8]]), ":",
                        color="black", label="SONIC pitch target")
    axes[1, 1].set_title("Waist joints")
    axes[1, 1].legend(ncol=2, fontsize=8)
    for axis in axes.flat:
        axis.set_xlabel("Time (s)")
        axis.set_ylabel("Angle (deg)")
        axis.grid(True, alpha=0.25)
    fig.suptitle(f"{args.episode.stem}: 885 vs SONIC ({encoder_mode} encoder)")
    fig.tight_layout()
    fig.savefig(output.with_suffix(".png"), dpi=150)
    plt.close(fig)

    print(f"[Compare] Saved {output.with_suffix('.npz')} and {output.with_suffix('.png')}")
    print(
        "[Compare] mean absolute error deg "
        f"base_pitch={np.mean(np.abs(source_base_pitch - sonic_base_pitch)):.2f}, "
        f"torso_pitch={np.mean(np.abs(source_torso_pitch - sonic_torso_pitch)):.2f}, "
        f"waist_pitch={np.rad2deg(np.mean(np.abs(source_joint_q[:, 8] - sonic_joint_q[:, 8]))):.2f}, "
        f"wrists={np.rad2deg(np.mean(np.abs(source_joint_q[:, :6] - sonic_joint_q[:, :6]))):.2f}"
    )


if __name__ == "__main__":
    main()
