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

from dataclasses import dataclass, field

from lerobot.cameras import CameraConfig

from ..config import RobotConfig


@RobotConfig.register_subclass("crp_arm")
@dataclass
class CRPArmConfig(RobotConfig):
    # Controller IPv4 (Ethernet) or legacy serial path passed to CrpRobotPy.connect.
    port: str

    cameras: dict[str, CameraConfig] = field(default_factory=dict)
    # Retries after ``RuntimeError`` from synchronous ``cam.read()``.
    camera_read_retries: int = 2

    # Adds ``gripper.pos`` to action features (and observation raw dict), not observation.state.
    use_gripper_feature: bool = False

    # Applied in ``connect()`` when set (recording often uses 80; deploy often lower).
    speed_ratio_on_connect: int | None = None

    # ``send_GJs`` / ``send_GPs`` register indices (must match controller).
    gj_register_primary: int = 10
    gj_register_secondary_init: int = 20
    gp_register: int = 10
    # Secondary GP register written only during EE/GP init (recording), not joint ``connect()``.
    gp_register_secondary_init: int = 20
    # ``init_matrix`` row count for both GJ (connect) and GP (EE streaming) buffers.
    gj_trajectory_group_size: int = 5
