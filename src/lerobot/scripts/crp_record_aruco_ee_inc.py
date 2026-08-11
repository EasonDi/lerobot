#!/usr/bin/env python

# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or governing permissions and
# limitations under the License.

"""
Record a LeRobot dataset while teleoperating a CRP arm from a **single ArUco cube**
(``bi_aruco_cubes``, default left hand) using **incremental GP** end-pose commands.

Control:
  - Cube clutch engage → re-anchor CRP pose ``p0`` (cube deltas are ~0).
  - While clutched: ``ee.xyz = p0.xyz + sign * scale * left_delta_xyz``;
    roll/pitch (and yaw by default) fixed; optional yaw from ``left_delta_rz``.
  - Clutch off → hold last GP command.
  - ``left_gripper`` in ``[0,1]`` (1=open) → CRP GOT0 in ``[0,1000]``.

Multiprocessing (OMY-style; teleop path):
  - ``spawn`` worker owns the ArUco camera + tracker + mapper; writes sparse EE/GOT targets.
  - ``fork`` worker LPF/interpolates those targets and runs ``send_GPs`` / ``set_GOT`` at
    ``aruco_gp_stream_hz`` (default 100) so dataset/camera fps does not throttle the arm.
  - Main loop only reads CRP observations and records frames.
  - Workers are **session-scoped** (started once for the whole recording run). Between episodes
    control is paused and an episode-reset handshake re-anchors ``p0`` without reconnecting
    the camera.
  - Optional OpenCV HUD in the spawn tracker (same UI as ``viz_bi_aruco_cubes.py``):
    origin LIVE/HELD/NONE, cube track, clutch. Enable with ``--aruco_show_viz=true`` (default).

  - ``--teleop_only=true``: drive the arm + HUD with no dataset create / frames / save
    (Esc to quit). No ``--dataset.*`` required in that mode.

Example (record):

```shell
python -m lerobot.scripts.crp_record_aruco_ee_inc \\
    --robot.type=crp_arm \\
    --robot.port=/dev/ttyUSB0 \\
    --robot.cameras='{wrist: {type: opencv, index_or_path: 0, width: 640, height: 480, fps: 30}}' \\
    --teleop.type=bi_aruco_cubes \\
    --teleop.camera.serial_number=CP0T263000CW \\
    --teleop.left_calibration_path=examples/aruco_cubes/calib/left_yaws.json \\
    --aruco_position_scale=10 \\
    --aruco_gp_stream_hz=100 \\
    --aruco_show_viz=true \\
    --dataset.repo_id=<user>/crp_aruco_ee_inc \\
    --dataset.num_episodes=10 \\
    --dataset.single_task="Pick and place" \\
    --display_data=false
```

Example (teleop only, no recording):

```shell
python -m lerobot.scripts.crp_record_aruco_ee_inc \\
    --teleop_only=true \\
    --robot.type=crp_arm \\
    --robot.port=<controller> \\
    --robot.cameras='{}' \\
    --teleop.type=bi_aruco_cubes \\
    --teleop.camera.serial_number=<serial> \\
    --teleop.left_calibration_path=examples/aruco_cubes/calib/left_yaws.json \\
    --aruco_position_scale=10 \\
    --aruco_show_viz=true
```
"""

from __future__ import annotations

import logging
import multiprocessing
import time
from dataclasses import asdict, dataclass, field
from pprint import pformat
from typing import Any

from lerobot.tools import TrajectoryProcessor

from lerobot.cameras import CameraConfig  # noqa: F401
from lerobot.cameras.opencv import OpenCVCameraConfig  # noqa: F401
from lerobot.cameras.orbbec import OrbbecCameraConfig  # noqa: F401
from lerobot.cameras.realsense import RealSenseCameraConfig  # noqa: F401
from lerobot.common.control_utils import (
    predict_action,
    sanity_check_dataset_name,
    sanity_check_dataset_robot_compatibility,
)
from lerobot.configs import parser
from lerobot.configs.dataset import DatasetRecordConfig as SharedDatasetRecordConfig
from lerobot.configs.policies import PreTrainedConfig
from lerobot.datasets import (
    LeRobotDataset,
    VideoEncodingManager,
    aggregate_pipeline_dataset_features,
    create_initial_features,
    safe_stop_image_writer,
)
from lerobot.policies.factory import make_policy, make_pre_post_processors
from lerobot.policies.pretrained import PreTrainedPolicy
from lerobot.processor import (
    PolicyAction,
    PolicyProcessorPipeline,
    RobotAction,
    RobotObservation,
    RobotProcessorPipeline,
    make_default_processors,
)
from lerobot.processor.rename_processor import rename_stats
from lerobot.robots import Robot, RobotConfig, make_robot_from_config
from lerobot.robots.crp_arm import CRPArm  # noqa: F401
from lerobot.robots.crp_arm.crp_arm import resolve_crp_joint_value
from lerobot.teleoperators import TeleoperatorConfig
from lerobot.teleoperators.bi_aruco_cubes import BiArucoCubes  # noqa: F401
from lerobot.teleoperators.bi_aruco_cubes.aruco_gp_streamer import ArucoGpInterpolator
from lerobot.teleoperators.bi_aruco_cubes.bi_aruco_crp_mapper import aruco_action_to_ee_dict
from lerobot.teleoperators.bi_aruco_cubes.config_bi_aruco_cubes import BiArucoCubesConfig
from lerobot.utils.constants import ACTION, SUBTASK
from lerobot.utils.device_utils import get_safe_torch_device
from lerobot.utils.feature_utils import build_dataset_frame, combine_feature_dicts, hw_to_dataset_features
from lerobot.utils.keyboard_input import is_headless
from lerobot.utils.robot_utils import precise_sleep
from lerobot.utils.utils import init_logging, log_say
from lerobot.utils.visualization_utils import init_rerun, log_rerun_data

CRP_RECORD_DEFAULT_SPEED_RATIO = 80
CRP_GP_STREAM_HZ_DEFAULT = 100.0


def _record_multiprocessing_context() -> "multiprocessing.context.BaseContext":
    """``fork`` so the GP sender child can reuse the connected ``robot`` / ``TrajectoryProcessor``."""
    return multiprocessing.get_context("fork")


def _aruco_spawn_context() -> "multiprocessing.context.BaseContext":
    """Fresh interpreter for ArUco camera / Orbbec SDK (avoid inheriting open handles)."""
    return multiprocessing.get_context("spawn")


def _copy_ee6(src: Any) -> list[float]:
    return [float(src[i]) for i in range(6)]


def _write_ee6(dst: Any, ee6: list[float] | tuple[float, ...]) -> None:
    for i in range(6):
        dst[i] = float(ee6[i])


def _spawn_aruco_track_worker(
    *,
    teleop_config: BiArucoCubesConfig,
    mapper_kwargs: dict[str, Any],
    stop_event: Any,
    paused: Any,
    shared_crp_ee: Any,
    shared_crp_ee_lock: Any,
    target_ee: Any,
    target_got: Any,
    target_gen: Any,
    target_lock: Any,
    engage_ee: Any,
    engage_got: Any,
    engage_gen: Any,
    engage_lock: Any,
    episode_reset_gen: Any,
    episode_reset_ee: Any,
    episode_reset_ack: Any,
    reset_lock: Any,
    display_action: Any,
    display_action_lock: Any,
    ready_event: Any,
    show_viz: bool = False,
    viz_window: str = "crp_aruco_teleop",
) -> None:
    """``spawn``: own ArUco camera + tracker + mapper; publish sparse EE/GOT targets."""
    from lerobot.cameras.opencv import OpenCVCameraConfig  # noqa: F401
    from lerobot.cameras.orbbec import OrbbecCameraConfig  # noqa: F401
    from lerobot.cameras.realsense import RealSenseCameraConfig  # noqa: F401

    from lerobot.teleoperators.bi_aruco_cubes import BiArucoCubes
    from lerobot.teleoperators.bi_aruco_cubes.bi_aruco_crp_mapper import (
        ArucoCrpEeMapConfig,
        ArucoCrpEeMapper,
    )

    log = logging.getLogger(__name__)
    teleop: BiArucoCubes | None = None
    last_reset_gen = 0
    cv2 = None
    if show_viz:
        import cv2 as _cv2

        cv2 = _cv2
        from lerobot.teleoperators.bi_aruco_cubes.viz_ui import render_teleop_ui
    try:
        teleop = BiArucoCubes(teleop_config)
        teleop.connect()
        mapper = ArucoCrpEeMapper(ArucoCrpEeMapConfig(**mapper_kwargs))
        with shared_crp_ee_lock:
            p0 = _copy_ee6(shared_crp_ee)
        mapper.reset(p0)
        was_clutch = False
        ready_event.set()
        log.info(
            "ArUco spawn tracker ready (arm=%s, viz=%s)",
            mapper.config.arm,
            show_viz,
        )

        while not stop_event.is_set():
            loop_t0 = time.perf_counter()
            with reset_lock:
                rg = int(episode_reset_gen.value)
                if rg != last_reset_gen:
                    reset_pose = _copy_ee6(episode_reset_ee)
                    mapper.reset(reset_pose)
                    was_clutch = False
                    last_reset_gen = rg
                    episode_reset_ack.value = rg
                    with target_lock:
                        _write_ee6(target_ee, reset_pose)
                        target_got.value = 1000
                        target_gen.value = int(target_gen.value) + 1

            # Keep the camera pipeline warm even while GP is paused between episodes.
            act = teleop.get_action()

            if show_viz and cv2 is not None:
                vis, tracked, _ = teleop.get_viz_frame()
                if vis is not None:
                    ui = render_teleop_ui(
                        vis_bgr=vis,
                        tracked=tracked,
                        action=act,
                        dt_ms=(time.perf_counter() - loop_t0) * 1e3,
                        footer_lines=(
                            "o clear origin (recording HUD)",
                            "clutch: flat ON / tip OFF",
                        ),
                    )
                    cv2.imshow(viz_window, ui)
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord("o"):
                        teleop.clear_held_origin()
                        log.info("Cleared held origin from teleop HUD")

            if bool(paused.value):
                precise_sleep(0.002)
                continue

            clutched = float(act.get(f"{mapper.config.arm}_clutch", 0.0)) > 0.5
            engage_pose: list[float] | None = None
            if clutched and not was_clutch:
                with shared_crp_ee_lock:
                    engage_pose = _copy_ee6(shared_crp_ee)
                mapper.on_clutch_engage(engage_pose)
            was_clutch = clutched

            ee6, got0, _ = mapper.step(act)
            if engage_pose is not None:
                with engage_lock:
                    _write_ee6(engage_ee, engage_pose)
                    engage_got.value = int(got0)
                    engage_gen.value = int(engage_gen.value) + 1
            with target_lock:
                _write_ee6(target_ee, ee6)
                target_got.value = int(got0)
                target_gen.value = int(target_gen.value) + 1

            if display_action_lock is not None and display_action is not None:
                with display_action_lock:
                    display_action.clear()
                    display_action.update({k: float(v) for k, v in act.items() if isinstance(v, (int, float))})
    except Exception:
        log.exception("ArUco spawn tracker failed")
        ready_event.set()
    finally:
        if show_viz and cv2 is not None:
            try:
                cv2.destroyWindow(viz_window)
            except Exception:
                pass
        if teleop is not None:
            try:
                teleop.disconnect()
            except Exception:
                log.exception("ArUco spawn tracker disconnect failed")


def _fork_aruco_gp_sender(
    *,
    robot: CRPArm,
    trajectory_processor: TrajectoryProcessor,
    stop_event: Any,
    paused: Any,
    stream_hz: float,
    segment_s: float,
    target_lpf: float,
    gripper_lpf: float,
    init_ee: list[float],
    target_ee: Any,
    target_got: Any,
    target_gen: Any,
    target_lock: Any,
    engage_ee: Any,
    engage_got: Any,
    engage_gen: Any,
    engage_lock: Any,
    episode_reset_gen: Any,
    episode_reset_ee: Any,
    episode_reset_ack: Any,
    reset_lock: Any,
    latest_gp6: Any,
    latest_got0: Any,
    cmd_lock: Any,
) -> None:
    """``fork``: interpolate sparse targets and stream ``send_GPs`` / ``set_GOT``."""
    log = logging.getLogger(__name__)
    interp = ArucoGpInterpolator(
        stream_hz=stream_hz,
        default_segment_s=segment_s,
        target_lpf_alpha=target_lpf,
        gripper_lpf_alpha=gripper_lpf,
    )
    interp.snap(init_ee, 1000)
    last_target_gen = -1
    last_engage_gen = -1
    last_reset_gen = 0
    last_got_sent = None
    period = 1.0 / float(stream_hz)
    t_next = time.perf_counter()
    try:
        while not stop_event.is_set():
            now = time.perf_counter()

            with reset_lock:
                rg = int(episode_reset_gen.value)
                if rg != last_reset_gen:
                    reset_pose = _copy_ee6(episode_reset_ee)
                    interp.snap(reset_pose, 1000)
                    with target_lock:
                        last_target_gen = int(target_gen.value)
                    with engage_lock:
                        last_engage_gen = int(engage_gen.value)
                    last_reset_gen = rg
                    episode_reset_ack.value = rg

            if bool(paused.value):
                ee, got = interp.latest_cmd
                robot.send_gp_endpose(trajectory_processor, ee)
                if got != last_got_sent:
                    robot.set_GOT(0, int(got))
                    last_got_sent = int(got)
                with cmd_lock:
                    _write_ee6(latest_gp6, ee)
                    latest_got0.value = int(got)
            else:
                with engage_lock:
                    eg = int(engage_gen.value)
                    if eg != last_engage_gen:
                        snap_ee = _copy_ee6(engage_ee)
                        snap_got = int(engage_got.value)
                        last_engage_gen = eg
                    else:
                        snap_ee = None
                        snap_got = 1000
                if snap_ee is not None:
                    interp.snap(snap_ee, snap_got)

                with target_lock:
                    tg = int(target_gen.value)
                    if tg != last_target_gen:
                        sample_ee = _copy_ee6(target_ee)
                        sample_got = int(target_got.value)
                        last_target_gen = tg
                    else:
                        sample_ee = None
                        sample_got = 1000
                if sample_ee is not None:
                    interp.set_sample(sample_ee, sample_got)

                ee, got = interp.evaluate(now)
                robot.send_gp_endpose(trajectory_processor, ee)
                if got != last_got_sent:
                    robot.set_GOT(0, int(got))
                    last_got_sent = int(got)
                with cmd_lock:
                    _write_ee6(latest_gp6, ee)
                    latest_got0.value = int(got)

            t_next += period
            dt = t_next - time.perf_counter()
            if dt > 0:
                precise_sleep(dt)
            else:
                t_next = time.perf_counter()
    except Exception:
        log.exception("ArUco fork GP sender failed")


@dataclass
class ArucoMpSession:
    """Session-scoped ArUco track + GP processes and shared IPC handles."""

    mp_manager: Any
    track_stop: Any
    gp_stop: Any
    track_process: Any
    gp_process: Any
    paused: Any
    shared_crp_ee: Any
    shared_crp_ee_lock: Any
    latest_gp6: Any
    latest_got0: Any
    cmd_lock: Any
    display_action: Any
    display_action_lock: Any
    episode_reset_gen: Any
    episode_reset_ee: Any
    episode_reset_ack_track: Any
    episode_reset_ack_gp: Any
    reset_lock: Any


def _start_aruco_mp_session(
    *,
    robot: CRPArm,
    trajectory_processor: TrajectoryProcessor,
    teleop_config: BiArucoCubesConfig,
    mapper_kwargs: dict[str, Any],
    init_ee: list[float],
    stream_hz: float,
    segment_s: float,
    target_lpf: float,
    gripper_lpf: float,
    show_viz: bool = False,
) -> ArucoMpSession:
    """Start spawn tracker + fork GP sender once for the whole recording run (initially paused)."""
    mp_ctx = _record_multiprocessing_context()
    spawn_ctx = _aruco_spawn_context()
    ee0 = [float(x) for x in init_ee[:6]]

    # Hot path: shared memory + OS locks. Must be created with the *spawn* context so the
    # ArUco tracker process can receive them (fork-context SemLocks cannot cross into spawn).
    # The fork GP sender inherits the same objects from the parent.
    shared_crp_ee = spawn_ctx.Array("d", ee0)
    shared_crp_ee_lock = spawn_ctx.Lock()
    target_ee = spawn_ctx.Array("d", ee0)
    target_got = spawn_ctx.Value("i", 1000)
    target_gen = spawn_ctx.Value("i", 0)
    target_lock = spawn_ctx.Lock()
    engage_ee = spawn_ctx.Array("d", ee0)
    engage_got = spawn_ctx.Value("i", 1000)
    engage_gen = spawn_ctx.Value("i", 0)
    engage_lock = spawn_ctx.Lock()
    latest_gp6 = spawn_ctx.Array("d", ee0)
    latest_got0 = spawn_ctx.Value("i", 1000)
    cmd_lock = spawn_ctx.Lock()
    paused = spawn_ctx.Value("i", 1)  # 1=paused, 0=running
    episode_reset_gen = spawn_ctx.Value("i", 0)
    episode_reset_ee = spawn_ctx.Array("d", ee0)
    episode_reset_ack_track = spawn_ctx.Value("i", 0)
    episode_reset_ack_gp = spawn_ctx.Value("i", 0)
    reset_lock = spawn_ctx.Lock()

    # Manager only for the sparse display-action dict (spawn-safe proxies).
    mp_manager = spawn_ctx.Manager()
    display_action = mp_manager.dict()
    display_action_lock = spawn_ctx.Lock()

    track_stop = spawn_ctx.Event()
    gp_stop = mp_ctx.Event()
    ready_event = spawn_ctx.Event()

    track_process = spawn_ctx.Process(
        target=_spawn_aruco_track_worker,
        name="aruco_track",
        daemon=True,
        kwargs={
            "teleop_config": teleop_config,
            "mapper_kwargs": mapper_kwargs,
            "stop_event": track_stop,
            "paused": paused,
            "shared_crp_ee": shared_crp_ee,
            "shared_crp_ee_lock": shared_crp_ee_lock,
            "target_ee": target_ee,
            "target_got": target_got,
            "target_gen": target_gen,
            "target_lock": target_lock,
            "engage_ee": engage_ee,
            "engage_got": engage_got,
            "engage_gen": engage_gen,
            "engage_lock": engage_lock,
            "episode_reset_gen": episode_reset_gen,
            "episode_reset_ee": episode_reset_ee,
            "episode_reset_ack": episode_reset_ack_track,
            "reset_lock": reset_lock,
            "display_action": display_action,
            "display_action_lock": display_action_lock,
            "ready_event": ready_event,
            "show_viz": bool(show_viz),
            "viz_window": "crp_aruco_teleop",
        },
    )
    track_process.start()
    if not ready_event.wait(timeout=60.0):
        track_stop.set()
        track_process.join(timeout=5.0)
        mp_manager.shutdown()
        raise RuntimeError("ArUco spawn tracker failed to become ready within 60s.")

    gp_process = mp_ctx.Process(
        target=_fork_aruco_gp_sender,
        name="aruco_gp_sender",
        daemon=True,
        kwargs={
            "robot": robot,
            "trajectory_processor": trajectory_processor,
            "stop_event": gp_stop,
            "paused": paused,
            "stream_hz": stream_hz,
            "segment_s": segment_s,
            "target_lpf": target_lpf,
            "gripper_lpf": gripper_lpf,
            "init_ee": list(ee0),
            "target_ee": target_ee,
            "target_got": target_got,
            "target_gen": target_gen,
            "target_lock": target_lock,
            "engage_ee": engage_ee,
            "engage_got": engage_got,
            "engage_gen": engage_gen,
            "engage_lock": engage_lock,
            "episode_reset_gen": episode_reset_gen,
            "episode_reset_ee": episode_reset_ee,
            "episode_reset_ack": episode_reset_ack_gp,
            "reset_lock": reset_lock,
            "latest_gp6": latest_gp6,
            "latest_got0": latest_got0,
            "cmd_lock": cmd_lock,
        },
    )
    gp_process.start()
    logging.info(
        "ArUco multiprocess session started (spawn track + fork GP @ %.1f Hz; paused until episode begin)",
        stream_hz,
    )
    return ArucoMpSession(
        mp_manager=mp_manager,
        track_stop=track_stop,
        gp_stop=gp_stop,
        track_process=track_process,
        gp_process=gp_process,
        paused=paused,
        shared_crp_ee=shared_crp_ee,
        shared_crp_ee_lock=shared_crp_ee_lock,
        latest_gp6=latest_gp6,
        latest_got0=latest_got0,
        cmd_lock=cmd_lock,
        display_action=display_action,
        display_action_lock=display_action_lock,
        episode_reset_gen=episode_reset_gen,
        episode_reset_ee=episode_reset_ee,
        episode_reset_ack_track=episode_reset_ack_track,
        episode_reset_ack_gp=episode_reset_ack_gp,
        reset_lock=reset_lock,
    )


def _stop_aruco_mp_session(session: ArucoMpSession | None) -> None:
    if session is None:
        return
    session.paused.value = 1
    session.gp_stop.set()
    session.track_stop.set()
    session.gp_process.join(timeout=5.0)
    session.track_process.join(timeout=8.0)
    session.mp_manager.shutdown()


def _aruco_mp_pause(session: ArucoMpSession) -> None:
    session.paused.value = 1


def _aruco_mp_begin_episode(session: ArucoMpSession, ee6: list[float], timeout_s: float = 5.0) -> None:
    """Pause-safe episode re-anchor: both workers ack reset, then unpause."""
    _aruco_mp_pause(session)
    with session.shared_crp_ee_lock:
        _write_ee6(session.shared_crp_ee, ee6)
    with session.reset_lock:
        _write_ee6(session.episode_reset_ee, ee6)
        new_gen = int(session.episode_reset_gen.value) + 1
        session.episode_reset_gen.value = new_gen
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout_s:
        if int(session.episode_reset_ack_track.value) >= new_gen and int(session.episode_reset_ack_gp.value) >= new_gen:
            session.paused.value = 0
            return
        precise_sleep(0.005)
    raise RuntimeError(
        f"ArUco episode reset handshake timed out after {timeout_s:.1f}s "
        f"(track_ack={session.episode_reset_ack_track.value}, "
        f"gp_ack={session.episode_reset_ack_gp.value}, want={new_gen})"
    )


def _ee_action_to_crp_endpose_list(action: dict[str, float]) -> list[float]:
    return [
        float(action.get("ee.x", 0.0)),
        float(action.get("ee.y", 0.0)),
        float(action.get("ee.z", 0.0)),
        float(action.get("ee.roll", 0.0)),
        float(action.get("ee.pitch", 0.0)),
        float(action.get("ee.yaw", 0.0)),
    ]


def _action_values_for_dataset_from_crp_joints(
    dataset: LeRobotDataset, read_joints: dict[str, Any]
) -> dict[str, float]:
    spec = dataset.features.get("action") or {}
    names: list[str] = list(spec.get("names") or [])
    if not names:
        return {f"j{i}.pos": resolve_crp_joint_value(read_joints, f"j{i}") for i in range(1, 7)}

    out: dict[str, float] = {}
    for name in names:
        if name in read_joints:
            out[name] = float(read_joints[name])
            continue
        if name.endswith(".pos"):
            motor = name.removesuffix(".pos")
            out[name] = resolve_crp_joint_value(read_joints, motor)
        else:
            out[name] = float(read_joints.get(name, 0.0))
    return out


@dataclass
class DatasetRecordConfig(SharedDatasetRecordConfig):
    subtask_list: list[str] | None = None
    rename_map: dict[str, str] = field(default_factory=dict)
    push_to_hub: bool = False

    def __post_init__(self):
        if not self.single_task:
            raise ValueError("You need to provide a task as argument in `single_task`.")


def init_crp_record_keyboard_listener(
    subtask_list: list[str] | None,
) -> tuple[Any, dict, dict[str, str]]:
    events: dict[str, bool] = {
        "exit_early": False,
        "rerecord_episode": False,
        "stop_recording": False,
    }
    subtask_state = {"current_subtask": subtask_list[0] if subtask_list else ""}

    if is_headless():
        logging.warning("Headless environment: keyboard inputs unavailable.")
        return None, events, subtask_state

    from pynput import keyboard

    def on_press(key):
        try:
            if key == keyboard.Key.right:
                print("Right arrow key pressed. Exiting loop...")
                events["exit_early"] = True
            elif key == keyboard.Key.left:
                print("Left arrow key pressed. Exiting loop and rerecord the last episode...")
                events["rerecord_episode"] = True
                events["exit_early"] = True
            elif key == keyboard.Key.esc:
                print("Escape key pressed. Stopping data recording...")
                events["stop_recording"] = True
                events["exit_early"] = True
            elif subtask_list and hasattr(key, "char") and key.char is not None and key.char.isdigit():
                idx = int(key.char) - 1
                if 0 <= idx < len(subtask_list):
                    subtask_state["current_subtask"] = subtask_list[idx]
                    print(f"Subtask -> [{key.char}] {subtask_list[idx]!r}")
        except Exception as e:
            print(f"Error handling key press: {e}")

    listener = keyboard.Listener(on_press=on_press)
    listener.start()
    if subtask_list:
        print("Subtask hotkeys: " + ", ".join(f"{i + 1}={s!r}" for i, s in enumerate(subtask_list)))
    return listener, events, subtask_state


def _wait_between_episodes(events: dict[str, bool], duration_s: float | int) -> None:
    duration_s = float(duration_s)
    if duration_s <= 0:
        return
    logging.getLogger(__name__).info(
        "Between episodes: GP stream stopped for %.1fs (reposition; → to skip wait).",
        duration_s,
    )
    start = time.perf_counter()
    while time.perf_counter() - start < duration_s:
        if events.get("exit_early"):
            events["exit_early"] = False
            break
        if events.get("stop_recording"):
            break
        precise_sleep(0.05)


@dataclass
class RecordConfig:
    robot: RobotConfig
    dataset: DatasetRecordConfig | None = None
    teleop: TeleoperatorConfig | None = None
    policy: PreTrainedConfig | None = None
    display_data: bool = False
    play_sounds: bool = True
    resume: bool = False
    # Drive CRP from ArUco without creating or writing a dataset (Esc to quit).
    teleop_only: bool = False
    # Main-loop observation pacing when teleop_only (GP stream uses aruco_gp_stream_hz).
    teleop_fps: int = 30
    # Session length when teleop_only; None = until Esc / stop_recording.
    teleop_time_s: float | None = None
    # ArUco → CRP mapping (single cube / single arm).
    aruco_arm: str = "left"
    aruco_position_scale: float = 10.0
    aruco_sign_x: float = 1.0
    aruco_sign_y: float = -1.0
    aruco_sign_z: float = -1.0
    aruco_use_yaw_from_cube: bool = False
    aruco_fixed_roll_deg: float = 0.0
    aruco_fixed_pitch_deg: float = 0.0
    aruco_fixed_yaw_deg: float = 0.0
    # Sparse ArUco samples → fixed-rate GP stream (decoupled from dataset.fps).
    aruco_gp_stream_hz: float = 100.0
    aruco_gp_segment_s: float = 1.0 / 30.0
    aruco_gp_target_lpf: float = 0.45
    aruco_gp_gripper_lpf: float = 0.45
    # OpenCV HUD in spawn tracker (origin LIVE/HELD/NONE + cube status). Off when headless.
    aruco_show_viz: bool = True

    def __post_init__(self):
        policy_path = parser.get_path_arg("policy")
        if policy_path:
            cli_overrides = parser.get_cli_overrides("policy")
            self.policy = PreTrainedConfig.from_pretrained(policy_path, cli_overrides=cli_overrides)
            self.policy.pretrained_path = policy_path

        if self.teleop is None and self.policy is None:
            raise ValueError("Choose a policy, a teleoperator or both to control the robot")

        if self.teleop_only:
            if self.teleop is None:
                raise ValueError("--teleop_only=true requires --teleop.type=bi_aruco_cubes")
            if self.policy is not None:
                raise ValueError("--teleop_only=true is incompatible with --policy")
            if self.resume:
                raise ValueError("--teleop_only=true is incompatible with --resume")
        elif self.dataset is None:
            raise ValueError("--dataset is required unless --teleop_only=true")

    @classmethod
    def __get_path_fields__(cls) -> list[str]:
        return ["policy"]


@safe_stop_image_writer
def record_loop(
    robot: Robot,
    events: dict,
    fps: int,
    teleop_action_processor: RobotProcessorPipeline[
        tuple[RobotAction, RobotObservation], RobotAction
    ],
    robot_action_processor: RobotProcessorPipeline[
        tuple[RobotAction, RobotObservation], RobotAction
    ],
    robot_observation_processor: RobotProcessorPipeline[
        RobotObservation, RobotObservation
    ],
    dataset: LeRobotDataset | None = None,
    mp_session: ArucoMpSession | None = None,
    policy: PreTrainedPolicy | None = None,
    preprocessor: PolicyProcessorPipeline[dict[str, Any], dict[str, Any]] | None = None,
    postprocessor: PolicyProcessorPipeline[PolicyAction, PolicyAction] | None = None,
    control_time_s: int | None = None,
    single_task: str | None = None,
    subtask_state: dict[str, str] | None = None,
    record_subtask: bool = False,
    display_data: bool = False,
    trajectory_processor: TrajectoryProcessor | None = None,
):
    if not isinstance(robot, CRPArm):
        raise TypeError("crp_record_aruco_ee_inc requires robot.type=crp_arm (CRPArm).")
    if dataset is not None and dataset.fps != fps:
        raise ValueError(f"The dataset fps should be equal to requested fps ({dataset.fps} != {fps}).")

    if policy is not None and preprocessor is not None and postprocessor is not None:
        policy.reset()
        preprocessor.reset()
        postprocessor.reset()

    if trajectory_processor is None:
        raise RuntimeError("trajectory_processor is required for GP streaming.")

    p0 = list(robot.get_current_endpose())
    robot.init_gp_registers(trajectory_processor, p0)
    logging.info(
        "ArUco EE-inc: p0 xyz=(%.4f %.4f %.4f) rpy=(%.1f %.1f %.1f) record=%dfps",
        p0[0],
        p0[1],
        p0[2],
        p0[3],
        p0[4],
        p0[5],
        fps,
    )

    use_mp_teleop = mp_session is not None and policy is None
    if use_mp_teleop:
        assert mp_session is not None
        _aruco_mp_begin_episode(mp_session, p0)
        logging.info("ArUco episode control unpaused (session-scoped workers)")

    timestamp = 0.0
    start_episode_t = time.perf_counter()
    control_time_s = float(control_time_s) if control_time_s is not None else float("inf")

    try:
        while timestamp < control_time_s:
            start_loop_t = time.perf_counter()

            if events.get("exit_early") or events.get("stop_recording"):
                break

            obs = robot.get_observation()
            obs_processed = robot_observation_processor(obs)

            # Keep clutch-engage anchor fresh for the spawn tracker.
            if use_mp_teleop and mp_session is not None:
                try:
                    cur = list(robot.get_current_endpose())
                    with mp_session.shared_crp_ee_lock:
                        _write_ee6(mp_session.shared_crp_ee, cur)
                except Exception:
                    logging.exception("Failed to refresh shared CRP endpose for ArUco clutch")

            if policy is not None and preprocessor is not None and postprocessor is not None:
                if dataset is None:
                    raise RuntimeError("policy recording requires a dataset for action feature names.")
                observation_frame = build_dataset_frame(dataset.features, obs_processed, prefix="observation")
                action_values = predict_action(
                    observation=observation_frame,
                    policy=policy,
                    device=get_safe_torch_device(policy.config.device),
                    preprocessor=preprocessor,
                    postprocessor=postprocessor,
                    use_amp=policy.config.use_amp,
                    task=single_task,
                    robot_type=robot.robot_type,
                )
                action_names = dataset.features["action"]["names"]
                act_processed_policy: RobotAction = {
                    f"{name}": float(action_values[i]) for i, name in enumerate(action_names)
                }
                robot_action_to_send = robot_action_processor((act_processed_policy, obs))
                if isinstance(robot_action_to_send, dict):
                    endpose_cmd = _ee_action_to_crp_endpose_list(robot_action_to_send)
                else:
                    endpose_cmd = [float(x) for x in robot_action_to_send]
                robot.send_gp_endpose(trajectory_processor, endpose_cmd)
                action_values = act_processed_policy
            elif use_mp_teleop and mp_session is not None:
                with mp_session.cmd_lock:
                    cmd_ee = _copy_ee6(mp_session.latest_gp6)
                    cmd_got = int(mp_session.latest_got0.value)
                action_values = aruco_action_to_ee_dict(cmd_ee, cmd_got)
                if display_data:
                    with mp_session.display_action_lock:
                        teleop_view = dict(mp_session.display_action)
                    action_values = {**action_values, **{f"teleop.{k}": v for k, v in teleop_view.items()}}
            else:
                logging.info("No policy or teleoperator; skipping action.")
                continue

            if dataset is not None:
                joint_snapshot = {
                    k.removesuffix(".pos"): float(v)
                    for k, v in obs.items()
                    if k.endswith(".pos") and isinstance(v, (int, float))
                }
                crp_arm_joint_values = _action_values_for_dataset_from_crp_joints(dataset, joint_snapshot)
                action_names_ds = list((dataset.features.get("action") or {}).get("names") or [])
                if "gripper.pos" in action_names_ds and isinstance(action_values, dict) and "gripper.pos" in action_values:
                    crp_arm_joint_values = {
                        **crp_arm_joint_values,
                        "gripper.pos": float(action_values["gripper.pos"]),
                    }

                observation_frame = build_dataset_frame(dataset.features, obs, prefix="observation")
                action_frame = build_dataset_frame(dataset.features, crp_arm_joint_values, prefix=ACTION)
                frame: dict[str, Any] = {**observation_frame, **action_frame, "task": single_task}
                if record_subtask and subtask_state is not None:
                    frame[SUBTASK] = subtask_state.get("current_subtask", "")
                dataset.add_frame(frame)

            if display_data:
                log_rerun_data(observation=obs, action=action_values if isinstance(action_values, dict) else {})

            dt = time.perf_counter() - start_loop_t
            precise_sleep(max(0.0, 1.0 / fps - dt))
            timestamp = time.perf_counter() - start_episode_t
    finally:
        # Keep workers alive across episodes; only pause GP streaming between them.
        if mp_session is not None:
            _aruco_mp_pause(mp_session)


@parser.wrap()
def record(cfg: RecordConfig) -> LeRobotDataset | None:
    init_logging()
    logging.info(pformat(asdict(cfg)))
    if cfg.display_data:
        init_rerun(session_name="recording_aruco")

    robot = make_robot_from_config(cfg.robot)
    if not isinstance(robot, CRPArm):
        raise TypeError("crp_record_aruco_ee_inc requires --robot.type=crp_arm")

    teleop_config: BiArucoCubesConfig | None = None
    if cfg.teleop is not None:
        if not isinstance(cfg.teleop, BiArucoCubesConfig):
            raise TypeError(
                f"crp_record_aruco_ee_inc teleop must be bi_aruco_cubes, got type={getattr(cfg.teleop, 'type', None)!r}"
            )
        teleop_config = cfg.teleop

    teleop_action_processor, robot_action_processor, robot_observation_processor = make_default_processors()

    mapper_kwargs = {
        "arm": cfg.aruco_arm,
        "position_scale": cfg.aruco_position_scale,
        "sign_x": cfg.aruco_sign_x,
        "sign_y": cfg.aruco_sign_y,
        "sign_z": cfg.aruco_sign_z,
        "use_yaw_from_cube": cfg.aruco_use_yaw_from_cube,
        "fixed_roll_deg": cfg.aruco_fixed_roll_deg,
        "fixed_pitch_deg": cfg.aruco_fixed_pitch_deg,
        "fixed_yaw_deg": cfg.aruco_fixed_yaw_deg,
    }

    dataset: LeRobotDataset | None = None
    policy = None
    preprocessor = None
    postprocessor = None
    subtask_list: list[str] | None = None

    if not cfg.teleop_only:
        assert cfg.dataset is not None
        subtask_list = cfg.dataset.subtask_list
        dataset_features = combine_feature_dicts(
            aggregate_pipeline_dataset_features(
                pipeline=teleop_action_processor,
                initial_features=create_initial_features(action=robot.action_features),
                use_videos=cfg.dataset.video,
            ),
            aggregate_pipeline_dataset_features(
                pipeline=robot_observation_processor,
                initial_features=create_initial_features(observation=robot.observation_features),
                use_videos=cfg.dataset.video,
            ),
        )
        if cfg.robot.type == "crp_arm" and getattr(cfg.robot, "use_gripper_feature", False):
            dataset_features = combine_feature_dicts(
                dataset_features,
                hw_to_dataset_features({"gripper.pos": float}, ACTION, use_video=cfg.dataset.video),
            )

        if cfg.dataset.subtask_list:
            from lerobot.datasets.feature_utils import subtask_column_feature

            dataset_features[SUBTASK] = subtask_column_feature()

        if cfg.resume:
            dataset = LeRobotDataset(
                cfg.dataset.repo_id,
                root=cfg.dataset.root,
                batch_encoding_size=cfg.dataset.video_encoding_batch_size,
                rgb_encoder=cfg.dataset.rgb_encoder,
                depth_encoder=cfg.dataset.depth_encoder,
                encoder_threads=cfg.dataset.encoder_threads,
                streaming_encoding=cfg.dataset.streaming_encoding,
                encoder_queue_maxsize=cfg.dataset.encoder_queue_maxsize,
            )
            if hasattr(robot, "cameras") and len(robot.cameras) > 0:
                dataset.start_image_writer(
                    num_processes=cfg.dataset.num_image_writer_processes,
                    num_threads=cfg.dataset.num_image_writer_threads_per_camera * len(robot.cameras),
                )
            sanity_check_dataset_robot_compatibility(dataset, robot, cfg.dataset.fps, dataset_features)
        else:
            sanity_check_dataset_name(cfg.dataset.repo_id, cfg.policy)
            dataset = LeRobotDataset.create(
                cfg.dataset.repo_id,
                cfg.dataset.fps,
                root=cfg.dataset.root,
                robot_type=robot.name,
                features=dataset_features,
                use_videos=cfg.dataset.video,
                image_writer_processes=cfg.dataset.num_image_writer_processes,
                image_writer_threads=cfg.dataset.num_image_writer_threads_per_camera * len(robot.cameras),
                batch_encoding_size=cfg.dataset.video_encoding_batch_size,
                rgb_encoder=cfg.dataset.rgb_encoder,
                depth_encoder=cfg.dataset.depth_encoder,
                encoder_threads=cfg.dataset.encoder_threads,
                streaming_encoding=cfg.dataset.streaming_encoding,
                encoder_queue_maxsize=cfg.dataset.encoder_queue_maxsize,
            )
            if cfg.dataset.subtask_list:
                from lerobot.policies.pi05.subtask_config_utils import write_subtask_vocab_to_dataset

                write_subtask_vocab_to_dataset(dataset.root, cfg.dataset.subtask_list)

        policy = None if cfg.policy is None else make_policy(cfg.policy, ds_meta=dataset.meta)
        if cfg.policy is not None:
            preprocessor, postprocessor = make_pre_post_processors(
                policy_cfg=cfg.policy,
                pretrained_path=cfg.policy.pretrained_path,
                dataset_stats=rename_stats(dataset.meta.stats, cfg.dataset.rename_map),
                preprocessor_overrides={
                    "device_processor": {"device": cfg.policy.device},
                    "rename_observations_processor": {"rename_map": cfg.dataset.rename_map},
                },
            )

    robot.connect()
    # ArUco teleop connects inside the spawn worker (not in the parent), like OMY ROS.

    listener, events, subtask_state = init_crp_record_keyboard_listener(subtask_list)
    record_subtask = bool(subtask_list)

    if robot.config.speed_ratio_on_connect is None:
        robot.set_speed_ratio(CRP_RECORD_DEFAULT_SPEED_RATIO)

    trajectory_processor = TrajectoryProcessor()
    mp_session: ArucoMpSession | None = None

    try:
        if teleop_config is not None and policy is None:
            init_ee = list(robot.get_current_endpose())
            show_viz = bool(cfg.aruco_show_viz) and not is_headless()
            if cfg.aruco_show_viz and not show_viz:
                logging.warning("aruco_show_viz requested but environment is headless; skipping HUD")
            mp_session = _start_aruco_mp_session(
                robot=robot,
                trajectory_processor=trajectory_processor,
                teleop_config=teleop_config,
                mapper_kwargs=mapper_kwargs,
                init_ee=init_ee,
                stream_hz=cfg.aruco_gp_stream_hz,
                segment_s=cfg.aruco_gp_segment_s,
                target_lpf=cfg.aruco_gp_target_lpf,
                gripper_lpf=cfg.aruco_gp_gripper_lpf,
                show_viz=show_viz,
            )

        if cfg.teleop_only:
            logging.info(
                "Teleop-only mode: no dataset I/O (fps=%d, time=%s). Esc to quit; → ends session early.",
                cfg.teleop_fps,
                "until Esc" if cfg.teleop_time_s is None else f"{cfg.teleop_time_s}s",
            )
            log_say("Teleop only", cfg.play_sounds)
            record_loop(
                robot=robot,
                events=events,
                fps=int(cfg.teleop_fps),
                teleop_action_processor=teleop_action_processor,
                robot_action_processor=robot_action_processor,
                robot_observation_processor=robot_observation_processor,
                mp_session=mp_session,
                dataset=None,
                control_time_s=cfg.teleop_time_s,
                display_data=cfg.display_data,
                trajectory_processor=trajectory_processor,
            )
            log_say("Stop teleop", cfg.play_sounds, blocking=True)
        else:
            assert dataset is not None and cfg.dataset is not None
            with VideoEncodingManager(dataset):
                recorded_episodes = 0
                while recorded_episodes < cfg.dataset.num_episodes and not events["stop_recording"]:
                    if record_subtask and cfg.dataset.subtask_list:
                        subtask_state["current_subtask"] = cfg.dataset.subtask_list[0]
                        print(
                            f"Episode {dataset.num_episodes}: "
                            f"subtask reset -> {subtask_state['current_subtask']!r}"
                        )
                    log_say(f"Recording episode {dataset.num_episodes}", cfg.play_sounds)
                    record_loop(
                        robot=robot,
                        events=events,
                        fps=cfg.dataset.fps,
                        teleop_action_processor=teleop_action_processor,
                        robot_action_processor=robot_action_processor,
                        robot_observation_processor=robot_observation_processor,
                        mp_session=mp_session,
                        policy=policy,
                        preprocessor=preprocessor,
                        postprocessor=postprocessor,
                        dataset=dataset,
                        control_time_s=cfg.dataset.episode_time_s,
                        single_task=cfg.dataset.single_task,
                        subtask_state=subtask_state if record_subtask else None,
                        record_subtask=record_subtask,
                        display_data=cfg.display_data,
                        trajectory_processor=trajectory_processor,
                    )

                    if not events["stop_recording"] and (
                        (recorded_episodes < cfg.dataset.num_episodes - 1) or events["rerecord_episode"]
                    ):
                        log_say("Reset the environment", cfg.play_sounds)
                        _wait_between_episodes(events, cfg.dataset.reset_time_s)

                    if events["rerecord_episode"]:
                        log_say("Re-record episode", cfg.play_sounds)
                        events["rerecord_episode"] = False
                        events["exit_early"] = False
                        dataset.clear_episode_buffer()
                        continue

                    dataset.save_episode()
                    recorded_episodes += 1

            log_say("Stop recording", cfg.play_sounds, blocking=True)
            if cfg.dataset.push_to_hub:
                dataset.push_to_hub(tags=cfg.dataset.tags, private=cfg.dataset.private)
    finally:
        _stop_aruco_mp_session(mp_session)
        robot.disconnect()
        if not is_headless() and listener is not None:
            listener.stop()

    log_say("Exiting", cfg.play_sounds)
    return dataset


def main():
    record()


if __name__ == "__main__":
    main()
