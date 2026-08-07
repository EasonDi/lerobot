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

"""Map ``bi_aruco_cubes`` teleop actions → CRP GP end-pose + GOT0 gripper.

Teleop provides clutch-relative ``{arm}_delta_{x,y,z,rz}``, ``{arm}_gripper``, ``{arm}_clutch``.
This mapper turns those into absolute CRP ``[x,y,z,roll,pitch,yaw]`` (degrees for RPY)
anchored at the robot pose when clutch engages (or at ``reset``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


CRP_GRIPPER_GOT0_MAX = 1000


@dataclass
class ArucoCrpEeMapConfig:
    """DOF / frame mapping from one ArUco cube hand to CRP GP."""

    # Which teleop prefix to use (single-arm: leave the other cube unused).
    arm: str = "left"
    # Extra scale on teleop deltas (meters / degrees already from teleop).
    position_scale: float = 1.0
    yaw_scale: float = 1.0
    # Axis signs into CRP frame (defaults match OMY EE-inc Y/Z flip habit).
    sign_x: float = 1.0
    sign_y: float = -1.0
    sign_z: float = -1.0
    # If False, yaw is ``fixed_yaw_deg``; if True, ``p0_yaw + yaw_scale * delta_rz``.
    use_yaw_from_cube: bool = False
    fixed_roll_deg: float = 0.0
    fixed_pitch_deg: float = 0.0
    fixed_yaw_deg: float = 0.0
    # Gripper: teleop 1=open, 0=closed → GOT0.
    gripper_open_is_one: bool = True


class ArucoCrpEeMapper:
    """Stateful mapper: clutch engage re-anchors to current CRP pose."""

    def __init__(self, config: ArucoCrpEeMapConfig | None = None):
        self.config = config or ArucoCrpEeMapConfig()
        self._p0_xyz = (0.0, 0.0, 0.0)
        self._p0_yaw = 0.0
        self._last_ee6 = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        self._was_clutch = False

    def reset(self, crp_endpose6: list[float] | tuple[float, ...]) -> None:
        """Call at episode start with ``robot.get_current_endpose()`` (xyz + rpy deg)."""
        ee = [float(x) for x in crp_endpose6]
        if len(ee) < 6:
            raise ValueError(f"expected 6-DoF endpose, got {len(ee)}")
        self._p0_xyz = (ee[0], ee[1], ee[2])
        self._p0_yaw = ee[5]
        self._last_ee6 = ee[:6]
        self._was_clutch = False

    def on_clutch_engage(self, crp_endpose6: list[float] | tuple[float, ...]) -> None:
        """Re-anchor CRP origin when cube clutch rises (deltas are ~0 at that instant)."""
        ee = [float(x) for x in crp_endpose6]
        self._p0_xyz = (ee[0], ee[1], ee[2])
        self._p0_yaw = ee[5]
        self._last_ee6 = ee[:6]

    def step(self, teleop_action: dict[str, Any]) -> tuple[list[float], int, bool]:
        """Map one teleop dict → (ee6, got0, clutched).

        When clutch is off, returns the last commanded ee6 (arm holds).
        """
        cfg = self.config
        prefix = cfg.arm
        clutched = float(teleop_action.get(f"{prefix}_clutch", 0.0)) > 0.5

        if clutched and not self._was_clutch:
            # Caller should have called on_clutch_engage with fresh CRP pose;
            # if not, keep previous p0 (still valid if reset() was used).
            pass
        self._was_clutch = clutched

        grip = float(teleop_action.get(f"{prefix}_gripper", 1.0))
        grip = max(0.0, min(1.0, grip))
        if not cfg.gripper_open_is_one:
            grip = 1.0 - grip
        got0 = int(max(0, min(CRP_GRIPPER_GOT0_MAX, round(grip * CRP_GRIPPER_GOT0_MAX))))

        if not clutched:
            return list(self._last_ee6), got0, False

        dx = cfg.position_scale * cfg.sign_x * float(teleop_action.get(f"{prefix}_delta_x", 0.0))
        dy = cfg.position_scale * cfg.sign_y * float(teleop_action.get(f"{prefix}_delta_y", 0.0))
        dz = cfg.position_scale * cfg.sign_z * float(teleop_action.get(f"{prefix}_delta_z", 0.0))
        x = self._p0_xyz[0] + dx
        y = self._p0_xyz[1] + dy
        z = self._p0_xyz[2] + dz

        roll = float(cfg.fixed_roll_deg)
        pitch = float(cfg.fixed_pitch_deg)
        if cfg.use_yaw_from_cube:
            yaw = self._p0_yaw + cfg.yaw_scale * float(teleop_action.get(f"{prefix}_delta_rz", 0.0))
        else:
            yaw = float(cfg.fixed_yaw_deg)

        ee6 = [x, y, z, roll, pitch, yaw]
        self._last_ee6 = ee6
        return ee6, got0, True


def aruco_action_to_ee_dict(ee6: list[float], got0: int) -> dict[str, float]:
    """CRP script / dataset helpers: ``ee.*`` plus ``gripper.pos`` as GOT0 float."""
    return {
        "ee.x": float(ee6[0]),
        "ee.y": float(ee6[1]),
        "ee.z": float(ee6[2]),
        "ee.roll": float(ee6[3]),
        "ee.pitch": float(ee6[4]),
        "ee.yaw": float(ee6[5]),
        "gripper.pos": float(got0),
    }
