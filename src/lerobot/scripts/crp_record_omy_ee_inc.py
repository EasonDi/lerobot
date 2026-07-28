# Copyright 2024 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Record a LeRobot dataset while teleoperating a CRP arm from an OMY_L100 master using **incremental GP**
commands from ROS **end-effector xyz** (no joint-angle mapping to CRP).

Control (episode-relative incremental; **OMY EE xyz → CRP GP**, no kinematics):
  ``dx,dy,dz = scale * (xyz_now - xyz_ref)`` then
  ``crp_xyz = (p0_x + dx, p0_y - dy, p0_z - dz)`` with fixed roll/pitch/yaw ``0°, 0°, 0°``
  (Y/Z flipped to match OMY teleop vs CRP frame). OMY EE xyz (after ``ros_ee_pose_position_scale``)
  comes from ``OMYL100.get_ros_end_effector_xyz_rpy_deg()`` — same ``PoseStamped`` subscription as the
  teleop node (``OMYL100Config.ros_end_effector_pose_topic``; empty uses ``OMY_L100.EE_STATES_TOPIC``).
  No separate EE ROS process in this script.  Main process waits without timeout for the first non-``None`` EE
  reading before starting the GP stream.  Arm commands use ``send_GPs`` only.

Gripper: unchanged — ``sensor_msgs/JointState`` + ``ros_gripper_joint_name`` → ``set_GOT`` /
dataset ``gripper.pos`` via ``_omy_rh_r1_to_got0``.

Multiprocessing: a ``spawn`` worker owns ROS + polls EE / gripper at ``CRP_GP_STREAM_HZ``; a ``fork`` worker runs ``send_GPs`` + ``set_GOT`` at the same cadence so **camera / dataset fps does not throttle** arm commands. Main loop only copies ``omy_display_action`` for processors / logging.

Other teleops (non-OMY): GP command from ``ee.x`` … ``ee.yaw`` in the processed action dict, assumed already in the CRP frame (pass-through, no transform).

Prerequisites:
  - OMY publishes ``JointState`` and (for arm GP) ``PoseStamped`` (see ``OMYL100Config.ros_end_effector_pose_topic``).
  - ``third_party/CrpRobotPy`` on disk; the CRP arm driver loads it lazily on first robot connect.

Example:

```shell
python -m lerobot.scripts.crp_record_omy_ee_inc \\
    --robot.type=crp_arm \\
    --robot.port=/dev/ttyUSB0 \\
    --robot.cameras='{wrist: {type: opencv, index_or_path: 0, width: 640, height: 480, fps: 30}}' \\
    --teleop.type=OMY_L100 \\
    --teleop.port=dummy \\
    --dataset.repo_id=<user>/crp_omy_ee_inc \\
    --dataset.num_episodes=10 \\
    --dataset.single_task="Pick and place" \\
    --dataset.subtask_list='["open the box", "pick up the block", "place block inside box"]' \\
    --display_data=false
```

Note: ``--teleop.port`` is required by the config schema but unused by OMY (connection is ROS-based).
"""

# TrajectoryProcessor lives in lerobot.tools.TrajProcessor (file TrajProcessor.py);
# lerobot.tools.__init__ re-exports it — use the package import, not lerobot.tools.TrajectoryProcessor.
from lerobot.tools import TrajectoryProcessor

import logging
import math
import multiprocessing
import time
from dataclasses import asdict, dataclass, field
from pprint import pformat
from typing import Any

from lerobot.cameras import CameraConfig  # noqa: F401
from lerobot.cameras.opencv import OpenCVCameraConfig  # noqa: F401
from lerobot.cameras.realsense import RealSenseCameraConfig  # noqa: F401
from lerobot.common.control_utils import (
    predict_action,
    sanity_check_dataset_name,
    sanity_check_dataset_robot_compatibility,
)
from lerobot.utils.keyboard_input import is_headless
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
from lerobot.robots.crp_arm import CRPArm  # noqa: F401 — registers crp_arm
from lerobot.robots.crp_arm.crp_arm import resolve_crp_joint_value
from lerobot.teleoperators import Teleoperator, TeleoperatorConfig, make_teleoperator_from_config
from lerobot.teleoperators.OMY_L100 import OMYL100  # noqa: F401 — registers OMY_L100
from lerobot.teleoperators.OMY_L100.OMY_L100 import EE_STATES_TOPIC
from lerobot.utils.constants import ACTION, SUBTASK
from lerobot.utils.device_utils import get_safe_torch_device
from lerobot.utils.feature_utils import build_dataset_frame, combine_feature_dicts, hw_to_dataset_features
from lerobot.utils.robot_utils import precise_sleep
from lerobot.utils.utils import init_logging, log_say
from lerobot.utils.visualization_utils import init_rerun, log_rerun_data


def _record_multiprocessing_context() -> "multiprocessing.context.BaseContext":
    """Use ``fork`` so the GP sender child can use the already-created ``robot`` / ``trajectory_processor``."""
    return multiprocessing.get_context("fork")


def _omy_spawn_context() -> "multiprocessing.context.BaseContext":
    """Fresh interpreter for OMY / EE workers so ``rclpy`` in spawn children is valid."""
    return multiprocessing.get_context("spawn")


def _spawn_omy_ee_gp_action_worker(
    *,
    teleop_cfg: dict[str, Any],
    omy_action_stop: Any,
    gp_cmd_lock: Any,
    latest_gp6: Any,
    shared_p0: Any,
    shared_omy_ref: Any,
    latest_obs_for_action_lock: Any,
    latest_obs_for_action: Any,
    omy_display_action_lock: Any,
    omy_display_action: Any,
    gripper_got_lock: Any,
    latest_got0_holder: Any,
    ros_gripper_joint_name: str,
) -> None:
    """``spawn`` process: ROS node + EE incremental GP targets + gripper GOT0 into Manager buffers."""
    import os

    import rclpy as _rclpy

    from lerobot.processor import make_default_processors
    from lerobot.teleoperators.OMY_L100 import OMYL100
    from lerobot.teleoperators.OMY_L100.config_OMY_L100 import OMYL100Config

    _orig_create_node = _rclpy.create_node

    def _create_node_spawn(name: str, *args: Any, **kwargs: Any):
        return _orig_create_node(f"{name}_spawn_{os.getpid()}", *args, **kwargs)

    _rclpy.create_node = _create_node_spawn
    teleop_action_processor, robot_action_processor, _unused_obs = make_default_processors()
    teleop: OMYL100 | None = None
    try:
        cfg = OMYL100Config(**teleop_cfg)
        teleop = OMYL100(cfg)
        teleop.connect()
        period = 1.0 / CRP_GP_STREAM_HZ
        t_next = time.perf_counter()
        while not omy_action_stop.is_set():
            act = teleop.get_action()

            obs_for_action: RobotObservation = {}
            if latest_obs_for_action_lock is not None and latest_obs_for_action is not None:
                with latest_obs_for_action_lock:
                    obs_for_action = dict(latest_obs_for_action.copy())

            act_processed = teleop_action_processor((act, obs_for_action))
            robot_action_to_send_tamp = robot_action_processor((act_processed, obs_for_action))

            ee_pair = teleop.get_ros_end_effector_xyz_rpy_deg()
            if ee_pair is not None:
                omy_now = [float(ee_pair[0][i]) for i in range(3)]
                p0 = [float(shared_p0[i]) for i in range(3)]
                ref = [float(shared_omy_ref[i]) for i in range(3)]
                gp6 = _omy_ee_delta_to_gp6(p0, ref, omy_now)
                with gp_cmd_lock:
                    # Avoid ``latest_gp6[:] = gp6`` on ``Manager().list`` — slice assign can fail to sync
                    # reliably across processes; fork GP sender would then repeat the initial pose forever.
                    for _i in range(6):
                        latest_gp6[_i] = gp6[_i]

            if ros_gripper_joint_name:
                got0 = _omy_rh_r1_to_got0(float(robot_action_to_send_tamp.get("gripper.pos", 0.0)))
                if gripper_got_lock is not None and latest_got0_holder is not None:
                    with gripper_got_lock:
                        latest_got0_holder[0] = got0

            if omy_display_action_lock is not None and omy_display_action is not None:
                with omy_display_action_lock:
                    omy_display_action.clear()
                    omy_display_action.update(act_processed)

            t_next += period
            dt = t_next - time.perf_counter()
            if dt > 0:
                precise_sleep(dt)
            else:
                t_next = time.perf_counter()
    finally:
        _rclpy.create_node = _orig_create_node
        if teleop is not None:
            try:
                teleop.disconnect()
            except Exception:
                logging.getLogger(__name__).exception("OMY EE spawn worker disconnect failed")


# EE/GP streaming cadence (spawn worker poll + fork sender); decoupled from dataset/camera fps.
CRP_GP_STREAM_HZ = 100.0

# Scale applied to OMY EE position **delta** (after ``ros_ee_pose_position_scale``), before adding to ``p0_crp``.
CRP_EE_OMY_DELTA_SCALE = 1.5

# Fixed CRP command orientation (deg), end-effector frame (same convention as ``read_end_pose_user``).
CRP_EE_FIXED_ROLL_DEG = 0.0
CRP_EE_FIXED_PITCH_DEG = 0.0
CRP_EE_FIXED_YAW_DEG = 0.0

# OMY ``rh_r1_joint`` gripper position → CRP GOT0 (0=closed, 1000=open): clip to [-15, 15], then linear map.
OMY_GRIPPER_RH_R1_CLIP_LO = -15.0
OMY_GRIPPER_RH_R1_CLIP_HI = 15.0
CRP_GRIPPER_GOT0_MAX = 1000

# Recording default when ``--robot.speed_ratio_on_connect`` is unset.
CRP_RECORD_DEFAULT_SPEED_RATIO = 80


def _omy_ee_delta_to_gp6(
    p0: tuple[float, float, float] | list[float],
    ref: list[float],
    omy_now: list[float],
) -> list[float]:
    """Map OMY EE xyz delta onto CRP GP xyz with fixed RPY; Y/Z use minus (teleop frame flip)."""
    d = [CRP_EE_OMY_DELTA_SCALE * (float(omy_now[i]) - float(ref[i])) for i in range(3)]
    return [
        float(p0[0]) + d[0],
        float(p0[1]) - d[1],
        float(p0[2]) - d[2],
        CRP_EE_FIXED_ROLL_DEG,
        CRP_EE_FIXED_PITCH_DEG,
        CRP_EE_FIXED_YAW_DEG,
    ]


def _omy_rh_r1_to_got0(raw: float) -> int:
    """Clamp OMY gripper joint (rad) to deg-ish range [-15, 15], map linearly to GOT0 in [0, 1000]."""
    raw = math.degrees(float(raw))
    c = max(OMY_GRIPPER_RH_R1_CLIP_LO, min(OMY_GRIPPER_RH_R1_CLIP_HI, raw))
    span = OMY_GRIPPER_RH_R1_CLIP_HI - OMY_GRIPPER_RH_R1_CLIP_LO
    v = float(CRP_GRIPPER_GOT0_MAX) * (c - OMY_GRIPPER_RH_R1_CLIP_LO) / span
    return int(max(0, min(CRP_GRIPPER_GOT0_MAX, round(v))))


def _ee_action_to_crp_endpose_list(action: dict[str, float]) -> list[float]:
    """Build a 6-DOF GP vector from ``ee.*`` keys; no coordinate transform (same frame as CRP)."""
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
    """Build flat action dict matching ``dataset.features['action']['names']`` for ``build_dataset_frame``."""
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
    """Shared dataset fields + CRP subtask / local defaults (``push_to_hub`` stays off unless set)."""

    subtask_list: list[str] | None = None
    rename_map: dict[str, str] = field(default_factory=dict)
    push_to_hub: bool = False

    def __post_init__(self):
        if not self.single_task:
            raise ValueError("You need to provide a task as argument in `single_task`.")


def init_crp_record_keyboard_listener(
    subtask_list: list[str] | None,
) -> tuple[Any, dict, dict[str, str]]:
    """Keyboard listener for recording: arrows/esc + digit keys to switch subtask (any order)."""
    events: dict[str, bool] = {
        "exit_early": False,
        "rerecord_episode": False,
        "stop_recording": False,
    }
    subtask_state = {"current_subtask": subtask_list[0] if subtask_list else ""}

    if is_headless():
        logging.warning(
            "Headless environment detected. Keyboard inputs (including subtask keys 1-9) are unavailable."
        )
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
        print("Subtask hotkeys (any order): " + ", ".join(f"{i + 1}={s!r}" for i, s in enumerate(subtask_list)))
        print(f"Current subtask: {subtask_state['current_subtask']!r}")
    return listener, events, subtask_state


def _wait_between_episodes(events: dict[str, bool], duration_s: float | int) -> None:
    """Idle between episodes: no GP / OMY→CRP streaming (reposition window); → and Esc still work."""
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
    teleop: Teleoperator | list[Teleoperator] | None = None,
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
        raise TypeError("crp_record_omy_ee_inc requires robot.type=crp_arm (CRPArm).")
    if dataset is not None and dataset.fps != fps:
        raise ValueError(f"The dataset fps should be equal to requested fps ({dataset.fps} != {fps}).")

    if isinstance(teleop, list):
        raise ValueError(
            "crp_record_omy_ee_inc does not support multi-teleop lists; use a single OMY_L100 (or other) teleop."
        )

    if policy is not None and preprocessor is not None and postprocessor is not None:
        policy.reset()
        preprocessor.reset()
        postprocessor.reset()

    mp_ctx = None
    mp_manager = None
    omy_action_stop: Any = None
    omy_action_update_process: Any = None
    omy_display_action_lock: Any = None
    omy_display_action: RobotAction | None = None
    latest_obs_for_action_lock: Any = None
    latest_obs_for_action: RobotObservation | None = None
    if dataset is not None and isinstance(teleop, OMYL100) and policy is None:
        mp_ctx = _record_multiprocessing_context()
        mp_manager = mp_ctx.Manager()
        omy_action_stop = mp_manager.Event()
        omy_display_action_lock = mp_manager.Lock()
        omy_display_action = mp_manager.dict()
        latest_obs_for_action_lock = mp_manager.Lock()
        latest_obs_for_action = mp_manager.dict()

    timestamp = 0
    start_episode_t = time.perf_counter()

    # Dedup ``set_GOT`` in the fork GP sender (and fallback main-thread path).
    last_got0_sent = [-10**9]

    gp_sender_stop: Any = None
    gp_sender_process: Any = None
    gp_cmd_lock: Any = None
    latest_gp6: Any = None
    latest_got0_holder: list[int] | Any | None = None
    gripper_got_lock: Any = None

    # Episode-local incremental EE state (OMY ROS xyz → CRP GP); copied into Manager lists for spawn worker.
    p0_crp: tuple[float, float, float] | None = None
    omy_ref_xyz: list[float] | None = None

    # Initialize GP registers on the CRP controller.
    if trajectory_processor is not None:
        if (
            dataset is not None
            and isinstance(teleop, OMYL100)
            and isinstance(robot, CRPArm)
            and policy is None
        ):
            if mp_ctx is None or mp_manager is None:
                raise RuntimeError("OMY multiprocess workers require a multiprocessing context.")
            p0 = robot.get_current_endpose()
            p0_crp = (float(p0[0]), float(p0[1]), float(p0[2]))
            _log = logging.getLogger(__name__)
            _log.info(
                "CRP initial endpose p0: xyz=(%.6f %.6f %.6f) rx_ry_rz_deg=(%.6f %.6f %.6f) "
                "(p0_crp = this xyz, used as incremental GP position origin)",
                float(p0[0]),
                float(p0[1]),
                float(p0[2]),
                float(p0[3]),
                float(p0[4]),
                float(p0[5]),
            )
            _cfg_ee = (getattr(teleop.config, "ros_end_effector_pose_topic", "") or "").strip()
            _resolved_ee_topic = _cfg_ee or EE_STATES_TOPIC
            _log.info(
                "EE wait [1/4] Entering OMY EE init: p0_crp=%s teleop.is_connected=%s "
                "ros_end_effector_pose_topic config=%r → effective PoseStamped topic=%r",
                p0_crp,
                getattr(teleop, "is_connected", None),
                getattr(teleop.config, "ros_end_effector_pose_topic", ""),
                _resolved_ee_topic,
            )
            _log.info(
                "EE wait [2/4] Blocking until get_ros_end_effector_xyz_rpy_deg() is not None "
                "(ROS must deliver first PoseStamped on %r; spin thread must be running).",
                _resolved_ee_topic,
            )
            _wait_t0 = time.perf_counter()
            _last_stall_log = _wait_t0
            _stall_iv = 2.0
            _iter = 0
            while teleop.get_ros_end_effector_xyz_rpy_deg() is None:
                _iter += 1
                _now = time.perf_counter()
                if _now - _last_stall_log >= _stall_iv:
                    _last_stall_log = _now
                    _ga = teleop.get_action()
                    _log.warning(
                        "EE wait [2/4] still blocked after %.1fs (iter≈%d): get_ros_end_effector_xyz_rpy_deg() "
                        "is still None. Check: (1) publisher on %r + QoS vs subscriber depth=10 "
                        "(2) ROS_DOMAIN_ID (3) joint_states OK? j1.pos=%.4f teleop.is_connected=%s",
                        _now - _wait_t0,
                        _iter,
                        _resolved_ee_topic,
                        float(_ga.get("j1.pos", 0.0)),
                        getattr(teleop, "is_connected", None),
                    )
                time.sleep(0.01)
            _dt_wait = time.perf_counter() - _wait_t0
            _log.info(
                "EE wait [3/4] First non-None EE after %.3fs (%d wait-loop iterations).",
                _dt_wait,
                _iter,
            )
            _ee0 = teleop.get_ros_end_effector_xyz_rpy_deg()
            assert _ee0 is not None
            omy_ref_xyz = [float(_ee0[0][0]), float(_ee0[0][1]), float(_ee0[0][2])]
            _log.info(
                "EE wait [4/4] First OMY EE scaled xyz=%s — starting GP stream (shared_omy_ref / send_GPs).",
                omy_ref_xyz,
            )
            init_pose = [
                p0_crp[0],
                p0_crp[1],
                p0_crp[2],
                CRP_EE_FIXED_ROLL_DEG,
                CRP_EE_FIXED_PITCH_DEG,
                CRP_EE_FIXED_YAW_DEG,
            ]
            shared_p0 = mp_manager.list([p0_crp[0], p0_crp[1], p0_crp[2]])
            shared_omy_ref = mp_manager.list([omy_ref_xyz[0], omy_ref_xyz[1], omy_ref_xyz[2]])
            gp_cmd_lock = mp_manager.Lock()
            latest_gp6 = mp_manager.list(list(init_pose))
            robot.init_gp_registers(trajectory_processor, init_pose)
            _grip_name = str(getattr(teleop.config, "ros_gripper_joint_name", "") or "")
            if _grip_name:
                latest_got0_holder = mp_manager.list([0])
                gripper_got_lock = mp_manager.Lock()
                init_grip = float(teleop.get_action().get("gripper.pos", 0.0))
                _init_got = _omy_rh_r1_to_got0(init_grip)
                robot.set_GOT(0, _init_got)
                latest_got0_holder[0] = _init_got
                last_got0_sent[0] = _init_got
            gp_sender_stop = mp_ctx.Event()

            def _fixed_rate_gp_sender() -> None:
                period = 1.0 / CRP_GP_STREAM_HZ
                t_next = time.perf_counter()
                assert latest_gp6 is not None
                assert gp_cmd_lock is not None
                assert gp_sender_stop is not None
                while not gp_sender_stop.is_set():
                    with gp_cmd_lock:
                        vec = list(latest_gp6)
                    robot.send_gp_endpose(trajectory_processor, vec)
                    if gripper_got_lock is not None and latest_got0_holder is not None:
                        with gripper_got_lock:
                            got_sent = int(latest_got0_holder[0])
                        robot.set_GOT(0, got_sent)
                    t_next += period
                    dt = t_next - time.perf_counter()
                    if dt > 0:
                        precise_sleep(dt)
                    else:
                        t_next = time.perf_counter()

            gp_sender_process = mp_ctx.Process(target=_fixed_rate_gp_sender, name="crp_gp_sender", daemon=True)
            gp_sender_process.start()

            assert omy_action_stop is not None
            omy_spawn_ctx = _omy_spawn_context()
            omy_action_update_process = omy_spawn_ctx.Process(
                target=_spawn_omy_ee_gp_action_worker,
                name="omy_ee_gp_update",
                daemon=True,
                kwargs={
                    "teleop_cfg": asdict(teleop.config),
                    "omy_action_stop": omy_action_stop,
                    "gp_cmd_lock": gp_cmd_lock,
                    "latest_gp6": latest_gp6,
                    "shared_p0": shared_p0,
                    "shared_omy_ref": shared_omy_ref,
                    "latest_obs_for_action_lock": latest_obs_for_action_lock,
                    "latest_obs_for_action": latest_obs_for_action,
                    "omy_display_action_lock": omy_display_action_lock,
                    "omy_display_action": omy_display_action,
                    "gripper_got_lock": gripper_got_lock,
                    "latest_got0_holder": latest_got0_holder,
                    "ros_gripper_joint_name": _grip_name,
                },
            )
            omy_action_update_process.start()
        else:
            robot.init_gp_registers(trajectory_processor, list(robot.get_current_endpose()))

    try:
        while timestamp < control_time_s:
            start_loop_t = time.perf_counter()

            if events["exit_early"]:
                events["exit_early"] = False
                break

            obs = robot.get_observation()
            if latest_obs_for_action_lock is not None and latest_obs_for_action is not None:
                with latest_obs_for_action_lock:
                    latest_obs_for_action.clear()
                    latest_obs_for_action.update(obs)
            obs_processed = robot_observation_processor(obs)

            if policy is not None or dataset is not None:
                observation_frame = build_dataset_frame(dataset.features, obs_processed, prefix="observation")

            if policy is not None and preprocessor is not None and postprocessor is not None:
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

            elif policy is None and isinstance(teleop, Teleoperator):
                if isinstance(teleop, OMYL100) and gp_sender_process is not None:
                    if omy_display_action_lock is not None and omy_display_action is not None:
                        with omy_display_action_lock:
                            act_processed_teleop = omy_display_action.copy()
                    else:
                        act_processed_teleop = {}
                else:
                    act = teleop.get_action()
                    act_processed_teleop = teleop_action_processor((act, obs))
            else:
                logging.info(
                    "No policy or teleoperator provided, skipping action generation."
                    "This is likely to happen when resetting the environment without a teleop device."
                    "The robot won't be at its rest position at the start of the next episode."
                )
                continue

            if policy is not None and act_processed_policy is not None:
                action_values = act_processed_policy
                robot_action_to_send = robot_action_processor((act_processed_policy, obs))
                if isinstance(robot_action_to_send, dict):
                    endpose_cmd = _ee_action_to_crp_endpose_list(robot_action_to_send)
                else:
                    endpose_cmd = [float(x) for x in robot_action_to_send]
                if trajectory_processor is not None:
                    robot.send_gp_endpose(trajectory_processor, endpose_cmd)
                else:
                    robot.send_endpose(endpose_cmd)
            else:
                action_values = act_processed_teleop
                robot_action_to_send_tamp = robot_action_processor((act_processed_teleop, obs))

                if isinstance(teleop, OMYL100):
                    if trajectory_processor is None:
                        raise RuntimeError("trajectory_processor is required for OMY EE incremental streaming (send_GPs).")
                    if gp_sender_process is None:
                        if p0_crp is None or omy_ref_xyz is None:
                            raise RuntimeError("OMY EE incremental state was not initialized (p0_crp / omy_ref_xyz).")
                        omy_now = None
                        _ee_fb = teleop.get_ros_end_effector_xyz_rpy_deg()
                        if _ee_fb is not None:
                            omy_now = [float(_ee_fb[0][i]) for i in range(3)]
                        if omy_now is not None:
                            endpose_cmd = _omy_ee_delta_to_gp6(p0_crp, omy_ref_xyz, omy_now)
                            robot.send_gp_endpose(trajectory_processor, endpose_cmd)
                        if getattr(teleop.config, "ros_gripper_joint_name", ""):
                            _got_fb = _omy_rh_r1_to_got0(float(robot_action_to_send_tamp.get("gripper.pos", 0.0)))
                            if _got_fb != last_got0_sent[0]:
                                robot.set_GOT(0, _got_fb)
                                last_got0_sent[0] = _got_fb
                else:
                    robot_action_to_send = _ee_action_to_crp_endpose_list(robot_action_to_send_tamp)
                    if trajectory_processor is not None:
                        robot.send_gp_endpose(trajectory_processor, robot_action_to_send)
                    else:
                        robot.send_endpose(robot_action_to_send)

            if dataset is not None:
                # Same joint snapshot as in this ``get_observation()`` call (avoids a second
                # ``read_joints()`` round-trip per frame on CRP).
                joint_snapshot = {
                    k.removesuffix(".pos"): float(v)
                    for k, v in obs.items()
                    if k.endswith(".pos") and isinstance(v, (int, float))
                }
                crp_arm_joint_values = _action_values_for_dataset_from_crp_joints(
                    dataset, joint_snapshot
                )
                action_names_ds = list((dataset.features.get("action") or {}).get("names") or [])
                if (
                    "gripper.pos" in action_names_ds
                    and isinstance(teleop, OMYL100)
                    and getattr(teleop.config, "ros_gripper_joint_name", "")
                    and policy is None
                ):
                    if gripper_got_lock is not None and latest_got0_holder is not None:
                        with gripper_got_lock:
                            _g_ds = float(latest_got0_holder[0])
                    else:
                        _g_ds = float(
                            _omy_rh_r1_to_got0(float(robot_action_to_send_tamp.get("gripper.pos", 0.0)))
                        )
                    crp_arm_joint_values = {**crp_arm_joint_values, "gripper.pos": _g_ds}

                action_frame = build_dataset_frame(dataset.features, crp_arm_joint_values, prefix="action")
                frame = {**observation_frame, **action_frame, "task": single_task}
                if record_subtask and subtask_state is not None:
                    frame[SUBTASK] = subtask_state["current_subtask"]
                dataset.add_frame(frame)

            if display_data:
                log_rerun_data(observation=obs_processed, action=action_values)

            dt_s = time.perf_counter() - start_loop_t
            precise_sleep(max(1 / fps - dt_s, 0.0))

            timestamp = time.perf_counter() - start_episode_t

    finally:
        if gp_sender_stop is not None:
            gp_sender_stop.set()
        if omy_action_stop is not None:
            omy_action_stop.set()
        if gp_sender_process is not None:
            gp_sender_process.join(timeout=5.0)
        if omy_action_update_process is not None:
            omy_action_update_process.join(timeout=8.0)
        if mp_manager is not None:
            mp_manager.shutdown()


@parser.wrap()
def record(cfg: RecordConfig) -> LeRobotDataset:
    init_logging()
    logging.info(pformat(asdict(cfg)))
    if cfg.display_data:
        init_rerun(session_name="recording")

    robot = make_robot_from_config(cfg.robot)
    if not isinstance(robot, CRPArm):
        raise TypeError("crp_record_omy_ee_inc requires --robot.type=crp_arm")
    teleop = make_teleoperator_from_config(cfg.teleop) if cfg.teleop is not None else None
    if isinstance(teleop, OMYL100):
        logging.info(
            "crp_record_omy_ee_inc: EE xyz from OMYL100.get_ros_end_effector_xyz_rpy_deg(); "
            "ros_end_effector_pose_topic=%r (empty → OMY_L100.EE_STATES_TOPIC).",
            getattr(teleop.config, "ros_end_effector_pose_topic", ""),
        )

    teleop_action_processor, robot_action_processor, robot_observation_processor = make_default_processors()

    dataset_features = combine_feature_dicts(
        aggregate_pipeline_dataset_features(
            pipeline=teleop_action_processor,
            initial_features=create_initial_features(
                action=robot.action_features,
            ),
            use_videos=cfg.dataset.video,
        ),
        aggregate_pipeline_dataset_features(
            pipeline=robot_observation_processor,
            initial_features=create_initial_features(observation=robot.observation_features),
            use_videos=cfg.dataset.video,
        ),
    )
    if (
        cfg.teleop is not None
        and cfg.teleop.type == "OMY_L100"
        and cfg.robot.type == "crp_arm"
        and getattr(cfg.teleop, "ros_gripper_joint_name", "")
    ):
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

    # connect() already applied speed_ratio_on_connect when set; else recording default.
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
