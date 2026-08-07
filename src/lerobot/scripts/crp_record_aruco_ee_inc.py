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

Streaming (teleop):
  ArUco / camera updates are sparse (~30 Hz). Each new mapped EE sample is LPF'd and
  linearly interpolated (smoothstep) up to ``aruco_gp_stream_hz`` (default 100) on a
  background thread so GP commands are not throttled by ``dataset.fps``. Dataset frames
  still follow ``dataset.fps``.

Uses one cube: leave the right cube unused (or do not print right IDs). Mapping lives in
``lerobot.teleoperators.bi_aruco_cubes.bi_aruco_crp_mapper``.

Example:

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
    --dataset.repo_id=<user>/crp_aruco_ee_inc \\
    --dataset.num_episodes=10 \\
    --dataset.single_task="Pick and place" \\
    --display_data=false
```
"""

from __future__ import annotations

import logging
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
from lerobot.teleoperators import Teleoperator, TeleoperatorConfig, make_teleoperator_from_config
from lerobot.teleoperators.bi_aruco_cubes import BiArucoCubes  # noqa: F401
from lerobot.teleoperators.bi_aruco_cubes.aruco_gp_streamer import ArucoCrpGpStreamer
from lerobot.teleoperators.bi_aruco_cubes.bi_aruco_crp_mapper import (
    ArucoCrpEeMapConfig,
    ArucoCrpEeMapper,
    aruco_action_to_ee_dict,
)
from lerobot.utils.constants import ACTION, SUBTASK
from lerobot.utils.device_utils import get_safe_torch_device
from lerobot.utils.feature_utils import build_dataset_frame, combine_feature_dicts, hw_to_dataset_features
from lerobot.utils.keyboard_input import is_headless
from lerobot.utils.robot_utils import precise_sleep
from lerobot.utils.utils import init_logging, log_say
from lerobot.utils.visualization_utils import init_rerun, log_rerun_data

CRP_RECORD_DEFAULT_SPEED_RATIO = 80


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
    dataset: DatasetRecordConfig
    teleop: TeleoperatorConfig | None = None
    policy: PreTrainedConfig | None = None
    display_data: bool = False
    play_sounds: bool = True
    resume: bool = False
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

    def __post_init__(self):
        policy_path = parser.get_path_arg("policy")
        if policy_path:
            cli_overrides = parser.get_cli_overrides("policy")
            self.policy = PreTrainedConfig.from_pretrained(policy_path, cli_overrides=cli_overrides)
            self.policy.pretrained_path = policy_path

        if self.teleop is None and self.policy is None:
            raise ValueError("Choose a policy, a teleoperator or both to control the robot")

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
    teleop: Teleoperator | None = None,
    policy: PreTrainedPolicy | None = None,
    preprocessor: PolicyProcessorPipeline[dict[str, Any], dict[str, Any]] | None = None,
    postprocessor: PolicyProcessorPipeline[PolicyAction, PolicyAction] | None = None,
    control_time_s: int | None = None,
    single_task: str | None = None,
    subtask_state: dict[str, str] | None = None,
    record_subtask: bool = False,
    display_data: bool = False,
    trajectory_processor: TrajectoryProcessor | None = None,
    aruco_mapper: ArucoCrpEeMapper | None = None,
    aruco_gp_stream_hz: float = 100.0,
    aruco_gp_segment_s: float = 1.0 / 30.0,
    aruco_gp_target_lpf: float = 0.45,
    aruco_gp_gripper_lpf: float = 0.45,
):
    if not isinstance(robot, CRPArm):
        raise TypeError("crp_record_aruco_ee_inc requires robot.type=crp_arm (CRPArm).")
    if dataset is not None and dataset.fps != fps:
        raise ValueError(f"The dataset fps should be equal to requested fps ({dataset.fps} != {fps}).")
    if isinstance(teleop, list):
        raise ValueError("crp_record_aruco_ee_inc expects a single teleoperator.")

    if policy is not None and preprocessor is not None and postprocessor is not None:
        policy.reset()
        preprocessor.reset()
        postprocessor.reset()

    if aruco_mapper is None:
        raise RuntimeError("aruco_mapper is required.")
    if trajectory_processor is None:
        raise RuntimeError("trajectory_processor is required for GP streaming.")

    p0 = list(robot.get_current_endpose())
    aruco_mapper.reset(p0)
    robot.init_gp_registers(trajectory_processor, p0)
    logging.info(
        "ArUco EE-inc: p0 xyz=(%.4f %.4f %.4f) rpy=(%.1f %.1f %.1f) arm=%s stream=%.1fHz record=%dfps",
        p0[0],
        p0[1],
        p0[2],
        p0[3],
        p0[4],
        p0[5],
        aruco_mapper.config.arm,
        aruco_gp_stream_hz,
        fps,
    )

    gp_streamer: ArucoCrpGpStreamer | None = None
    if teleop is not None and policy is None:
        # Teleop path: sparse ArUco samples → LPF + upsample → 100 Hz GP (not tied to dataset fps).
        gp_streamer = ArucoCrpGpStreamer(
            send_ee=lambda vec: robot.send_gp_endpose(trajectory_processor, vec),
            send_got=lambda g: robot.set_GOT(0, int(g)),
            stream_hz=aruco_gp_stream_hz,
            default_segment_s=aruco_gp_segment_s,
            target_lpf_alpha=aruco_gp_target_lpf,
            gripper_lpf_alpha=aruco_gp_gripper_lpf,
        )
        gp_streamer.start(p0, got0=1000)

    was_clutch = False
    timestamp = 0
    start_episode_t = time.perf_counter()
    control_time_s = float(control_time_s) if control_time_s is not None else float("inf")

    try:
        while timestamp < control_time_s:
            start_loop_t = time.perf_counter()

            if events.get("exit_early") or events.get("stop_recording"):
                break

            obs = robot.get_observation()
            obs_processed = robot_observation_processor(obs)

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
            elif teleop is not None:
                act = teleop.get_action()
                act_processed = teleop_action_processor((act, obs))

                clutched = float(act_processed.get(f"{aruco_mapper.config.arm}_clutch", 0.0)) > 0.5
                if clutched and not was_clutch:
                    engage_pose = list(robot.get_current_endpose())
                    aruco_mapper.on_clutch_engage(engage_pose)
                    if gp_streamer is not None:
                        ee_hold, got_hold = gp_streamer.latest_cmd
                        gp_streamer.snap(engage_pose, got_hold)
                was_clutch = clutched

                ee6, got0, _ = aruco_mapper.step(act_processed)
                if gp_streamer is not None:
                    gp_streamer.set_sample(ee6, got0)
                    cmd_ee, cmd_got = gp_streamer.latest_cmd
                    action_values = aruco_action_to_ee_dict(cmd_ee, cmd_got)
                else:
                    ee_dict = aruco_action_to_ee_dict(ee6, got0)
                    robot_action_to_send = robot_action_processor((ee_dict, obs))
                    endpose_cmd = _ee_action_to_crp_endpose_list(
                        robot_action_to_send if isinstance(robot_action_to_send, dict) else ee_dict
                    )
                    robot.send_gp_endpose(trajectory_processor, endpose_cmd)
                    robot.set_GOT(0, got0)
                    action_values = ee_dict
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
        if gp_streamer is not None:
            gp_streamer.stop()


@parser.wrap()
def record(cfg: RecordConfig) -> LeRobotDataset:
    init_logging()
    logging.info(pformat(asdict(cfg)))
    if cfg.display_data:
        init_rerun(session_name="recording_aruco")

    robot = make_robot_from_config(cfg.robot)
    if not isinstance(robot, CRPArm):
        raise TypeError("crp_record_aruco_ee_inc requires --robot.type=crp_arm")
    teleop = make_teleoperator_from_config(cfg.teleop) if cfg.teleop is not None else None
    if teleop is not None and not isinstance(teleop, BiArucoCubes):
        logging.warning(
            "teleop.type=%r is not bi_aruco_cubes; mapper still expects {arm}_delta_* / clutch / gripper keys.",
            getattr(cfg.teleop, "type", None),
        )

    teleop_action_processor, robot_action_processor, robot_observation_processor = make_default_processors()

    mapper = ArucoCrpEeMapper(
        ArucoCrpEeMapConfig(
            arm=cfg.aruco_arm,
            position_scale=cfg.aruco_position_scale,
            sign_x=cfg.aruco_sign_x,
            sign_y=cfg.aruco_sign_y,
            sign_z=cfg.aruco_sign_z,
            use_yaw_from_cube=cfg.aruco_use_yaw_from_cube,
            fixed_roll_deg=cfg.aruco_fixed_roll_deg,
            fixed_pitch_deg=cfg.aruco_fixed_pitch_deg,
            fixed_yaw_deg=cfg.aruco_fixed_yaw_deg,
        )
    )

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
    preprocessor = None
    postprocessor = None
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
    if teleop is not None:
        teleop.connect()

    listener, events, subtask_state = init_crp_record_keyboard_listener(cfg.dataset.subtask_list)
    record_subtask = bool(cfg.dataset.subtask_list)

    if robot.config.speed_ratio_on_connect is None:
        robot.set_speed_ratio(CRP_RECORD_DEFAULT_SPEED_RATIO)

    trajectory_processor = TrajectoryProcessor()

    with VideoEncodingManager(dataset):
        recorded_episodes = 0
        while recorded_episodes < cfg.dataset.num_episodes and not events["stop_recording"]:
            if record_subtask and cfg.dataset.subtask_list:
                subtask_state["current_subtask"] = cfg.dataset.subtask_list[0]
                print(f"Episode {dataset.num_episodes}: subtask reset -> {subtask_state['current_subtask']!r}")
            log_say(f"Recording episode {dataset.num_episodes}", cfg.play_sounds)
            record_loop(
                robot=robot,
                events=events,
                fps=cfg.dataset.fps,
                teleop_action_processor=teleop_action_processor,
                robot_action_processor=robot_action_processor,
                robot_observation_processor=robot_observation_processor,
                teleop=teleop,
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
                aruco_mapper=mapper,
                aruco_gp_stream_hz=cfg.aruco_gp_stream_hz,
                aruco_gp_segment_s=cfg.aruco_gp_segment_s,
                aruco_gp_target_lpf=cfg.aruco_gp_target_lpf,
                aruco_gp_gripper_lpf=cfg.aruco_gp_gripper_lpf,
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
    robot.disconnect()
    if teleop is not None:
        teleop.disconnect()
    if not is_headless() and listener is not None:
        listener.stop()
    if cfg.dataset.push_to_hub:
        dataset.push_to_hub(tags=cfg.dataset.tags, private=cfg.dataset.private)
    log_say("Exiting", cfg.play_sounds)
    return dataset


def main():
    record()


if __name__ == "__main__":
    main()
