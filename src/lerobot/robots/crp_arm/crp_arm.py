#!/usr/bin/env python

# Copyright 2025 The HuggingFace Inc. team. All rights reserved.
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

import logging
import os
import time
from functools import cached_property
from pathlib import Path
from typing import Any, TextIO

from lerobot.cameras.utils import make_cameras_from_configs
from lerobot.utils.errors import DeviceAlreadyConnectedError, DeviceNotConnectedError

from ..robot import Robot
from .config_crp_arm import CRPArmConfig
from ._sdk import import_crp_robot_py


logger = logging.getLogger(__name__)


def resolve_crp_joint_value(read_joints: dict[str, Any], motor: str) -> float:
    """Look up one joint from CrpRobotPy ``read_joints()`` (key names vary by SDK)."""
    candidates: list[str] = [motor, motor.upper(), motor.lower()]
    if motor.startswith("j") and len(motor) >= 2 and motor[1:].isdigit():
        n = motor[1:]
        candidates.extend((f"joint{n}", f"Joint{n}"))
    for k in candidates:
        if k in read_joints:
            return float(read_joints[k])
    return 0.0


def _six_joint_values_from_sdk_dict(crp_raw: dict[str, Any]) -> list[float]:
    """Map ``read_joints()`` dict to ``[j1..j6]``."""
    return [resolve_crp_joint_value(crp_raw, f"j{i}") for i in range(1, 7)]


class CRPArm(Robot):

    config_class = CRPArmConfig
    name = "crp_arm"

    def __init__(self, config: CRPArmConfig):
        super().__init__(config)
        self.config = config

        CrpRobotPy, _ = import_crp_robot_py()
        self.crp_arm_robot = CrpRobotPy()

        self.crp_joints = {
            "j1": float,
            "j2": float,
            "j3": float,
            "j4": float,
            "j5": float,
            "j6": float,
        }

        self.cameras = make_cameras_from_configs(config.cameras)
        self._gj_traj = None
        self._action_log_file: TextIO | None = None
        self._action_log_t0: float | None = None

    @property
    def _motors_ft(self) -> dict[str, type]:
        return {f"{joint}.pos": joint_type for joint, joint_type in self.crp_joints.items()}
    
    @property
    def _cameras_ft(self) -> dict[str, tuple]:
        return {
            cam: (self.config.cameras[cam].height, self.config.cameras[cam].width, 3) for cam in self.cameras
        }

    
    @cached_property
    def observation_features(self) -> dict[str, type | tuple]:
        # Joints + cameras only. ``gripper.pos`` is intentionally omitted here so
        # ``observation.state`` stays 6-D (gripper lives in ``action`` only when enabled).
        # ``get_observation`` still adds ``gripper.pos`` to the raw dict when ``use_gripper_feature``
        # for deploy hold-pose and logging.
        return {**self._motors_ft, **self._cameras_ft}

    @cached_property
    def action_features(self) -> dict[str, type]:
        out = dict(self._motors_ft)
        if self.config.use_gripper_feature:
            out["gripper.pos"] = float
        return out


    @property
    def is_connected(self) -> bool:
        return self.crp_arm_robot.is_connected() and all(cam.is_connected for cam in self.cameras.values())

    def connect(self, calibrate: bool = True) -> None:
        """
        We assume that at connection time, arm is in a rest position,
        and torque can be safely disabled to run calibration.
        """
        if self.is_connected:
            raise DeviceAlreadyConnectedError(f"{self} already connected")
        # self.bus.connect() #连接电机
        # if not self.is_calibrated and calibrate:
        #     logger.info(
        #         "Mismatch between calibration values in the motor and the calibration file or no calibration file found"
        #     )
        #     self.calibrate()

        self.crp_arm_robot.connect(self.config.port)
        self.crp_arm_robot.servo_power_on()
        _, RobotMode = import_crp_robot_py()
        self.crp_arm_robot.switch_work_mode(RobotMode.Auto)

        from lerobot.tools import TrajectoryProcessor

        self._gj_traj = TrajectoryProcessor(
            max_points=1,
            max_joints=self.config.gj_trajectory_group_size,
        )
        init_j = _six_joint_values_from_sdk_dict(self.crp_arm_robot.read_joints())
        init_matrix = self._gj_traj.init_matrix(init_j, self.config.gj_trajectory_group_size)
        self.send_GJs(self.config.gj_register_primary, init_matrix)
        self.send_GJs(self.config.gj_register_secondary_init, init_matrix)

        for cam in self.cameras.values():
            cam.connect()

        self.configure()
        if self.config.speed_ratio_on_connect is not None:
            self.set_speed_ratio(int(self.config.speed_ratio_on_connect))
        logger.info(f"{self} connected.")


    def disconnect(self):
        if not self.is_connected:
            raise DeviceNotConnectedError(f"{self} is not connected.")

        self.crp_arm_robot.servo_power_off()
        self.crp_arm_robot.disconnect()

        for cam in self.cameras.values():
            cam.disconnect()

        self._close_action_log()
        self._gj_traj = None
        logger.info(f"{self} disconnected.")




    # 校准
    @property
    def is_calibrated(self) -> bool:
        return True

    def calibrate(self) -> None:
        pass


    def configure(self) -> None:
        pass



    def read_observation_cameras(self) -> dict[str, Any]:
        """Read camera frames without touching arm proprio (safe to call outside robot I/O lock).

        Synchronous ``cam.read()`` on the caller thread (same as ``lerobot_camera_stream``).
        Background ``async_read`` + long timeouts starved under GIL when recording threads
        compete with the camera read thread, yielding multi-second gaps between frames.
        """
        if not self.is_connected:
            raise DeviceNotConnectedError(f"{self} is not connected.")

        images: dict[str, Any] = {}
        n_retries = int(self.config.camera_read_retries)
        for cam_key, cam in self.cameras.items():
            start = time.perf_counter()
            for attempt in range(n_retries + 1):
                try:
                    images[cam_key] = cam.read()
                    break
                except RuntimeError:
                    if attempt >= n_retries:
                        raise
                    logger.warning(
                        "%s camera %r read failed (%s/%s attempts); retrying after short delay",
                        self,
                        cam_key,
                        attempt + 1,
                        n_retries + 1,
                    )
                    time.sleep(0.005)
            dt_ms = (time.perf_counter() - start) * 1e3
            logger.debug(f"{self} read {cam_key}: {dt_ms:.1f}ms")
        return images

    def _read_proprio_observation(self) -> dict[str, Any]:
        """Read joint (and optional gripper) state from the arm controller."""
        start = time.perf_counter()
        crp_joints_dict = self.crp_arm_robot.read_joints()
        obs_dict = {f"{motor}.pos": val for motor, val in crp_joints_dict.items()}
        dt_ms = (time.perf_counter() - start) * 1e3
        logger.debug(f"{self} read state: {dt_ms:.1f}ms")

        if self.config.use_gripper_feature:
            obs_dict["gripper.pos"] = float(self.get_GOT(0))

        return obs_dict

    def get_observation(self, include_images: bool = True) -> dict[str, Any]:
        if not self.is_connected:
            raise DeviceNotConnectedError(f"{self} is not connected.")

        obs_dict: dict[str, Any] = {}
        if include_images:
            # Cameras first, then proprio so ``observation.state`` matches image capture time.
            obs_dict.update(self.read_observation_cameras())

        obs_dict.update(self._read_proprio_observation())
        return obs_dict

    def _close_action_log(self) -> None:
        if self._action_log_file is not None:
            self._action_log_file.close()
            self._action_log_file = None
            self._action_log_t0 = None

    def _log_sent_action(self, sent: dict[str, Any]) -> None:
        """Append one row of actually-sent joint/gripper values (``CRP_ACTION_LOG_PATH``)."""
        log_path = os.environ.get("CRP_ACTION_LOG_PATH", "crp_deploy_actions.txt")
        if self._action_log_file is None:
            Path(log_path).parent.mkdir(parents=True, exist_ok=True)
            self._action_log_file = open(log_path, "w", encoding="utf-8", buffering=1)
            self._action_log_t0 = time.perf_counter()
            self._action_log_file.write("# timestamp_s j1 j2 j3 j4 j5 j6 gripper\n")
            logger.info("%s logging sent actions to %s", self, log_path)
        t = time.perf_counter() - (self._action_log_t0 or 0.0)
        joints = [sent[f"j{i}.pos"] for i in range(1, 7)]
        grip = sent.get("gripper.pos", float("nan"))
        self._action_log_file.write(
            f"{t:.6f} " + " ".join(f"{v:.4f}" for v in joints) + f" {grip:.1f}\n"
        )

    def send_action(self, action: dict[str, Any]) -> dict[str, Any]:
        """Command arm joints via ``TrajectoryProcessor`` + ``set_GJs``.

        Returns the joint (and optional gripper) values actually written to the controller.
        """
        if not self.is_connected:
            raise DeviceNotConnectedError(f"{self} is not connected.")

        joint_keys = [f"j{i}.pos" for i in range(1, 7)]
        if all(k in action for k in joint_keys):
            joint_vec = [float(action[k]) for k in joint_keys]
        else:
            crp_raw = self.crp_arm_robot.read_joints()
            joint_vec = _six_joint_values_from_sdk_dict(crp_raw)
            for i, k in enumerate(joint_keys):
                if k in action:
                    joint_vec[i] = float(action[k])

        sent: dict[str, Any] = {f"j{i}.pos": joint_vec[i - 1] for i in range(1, 7)}

        if self._gj_traj is None:
            raise DeviceNotConnectedError(
                f"{self}: GJ trajectory buffer missing; connect() must finish successfully."
            )
        self._gj_traj.write_joint(joint_vec)
        self.send_GJs(self.config.gj_register_primary, self._gj_traj.read_joints())
        if "gripper.pos" in action and self.config.use_gripper_feature:
            got0 = int(max(0, min(1000, round(float(action["gripper.pos"])))))
            self.set_GOT(0, got0)
            sent["gripper.pos"] = float(got0)

        self._log_sent_action(sent)
        return sent


    def send_endpose(self, endpose: list[float]):
        """One-shot ``movel_user`` (not used by OMY GP streaming)."""
        if len(endpose) != 6:
            logger.error("%s endpose must contain 6 values", self)
            return

        try:
            _ = self.crp_arm_robot.movel_user(endpose)
        except Exception:
            logger.exception("%s movel_user failed", self)

    def send_gp_endpose(self, trajectory_processor: Any, vec6: list[float]) -> None:
        """Send one 6-D endpose as a ``gj_trajectory_group_size``×6 GP matrix on ``gp_register``."""
        group = int(self.config.gj_trajectory_group_size)
        mat = trajectory_processor.init_matrix([float(x) for x in vec6], group_size=group)
        self.send_GPs(int(self.config.gp_register), mat)

    def init_gp_registers(self, trajectory_processor: Any, vec6: list[float]) -> None:
        """Write the same GP matrix to primary + secondary GP registers (EE stream startup)."""
        group = int(self.config.gj_trajectory_group_size)
        mat = trajectory_processor.init_matrix([float(x) for x in vec6], group_size=group)
        self.send_GPs(int(self.config.gp_register), mat)
        self.send_GPs(int(self.config.gp_register_secondary_init), mat)

    def send_GPs(self, start_index: int, GPs: list[float]):
        self.crp_arm_robot.set_GPs(start_index, GPs)
        return

    def send_GJs(self, start_index: int, GJs: list[float]):
        self.crp_arm_robot.set_GJs(start_index, GJs)
        return

    def set_GI(self, index: int, value: int) -> bool:
        self.crp_arm_robot.set_GI(index, value)
        return

    def get_GI(self, index: int) -> int:
        return self.crp_arm_robot.get_GI(index)

    def set_GOT(self, index: int, value: int) -> bool:
        """Set gripper output target register (e.g. GOT0: 0=closed .. 1000=open, per controller)."""
        return bool(self.crp_arm_robot.set_GOT(index, value))

    def get_GOT(self, index: int) -> int:
        """Read gripper output target register (int64 in SDK; typically 0..1000 for GOT0)."""
        return int(self.crp_arm_robot.get_GOT(index))


    def set_speed_ratio(self, ratio: int):
        self.crp_arm_robot.set_speed_ratio(ratio)
        return
    
    def get_speed_ratio(self) -> int:
        return self.crp_arm_robot.get_speed_ratio()
    
    def get_current_endpose(self) -> list[float]:
        """
        获取当前末端位置姿态
        返回: [x, y, z, roll, pitch, yaw]
        """
        x, y, z, roll, pitch, yaw = self.crp_arm_robot.read_end_pose_user()
        return [x, y, z, roll, pitch, yaw]
    