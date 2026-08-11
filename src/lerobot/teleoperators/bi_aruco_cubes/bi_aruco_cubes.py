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

"""Bimanual ArUco-cube teleoperator (table origin + two hand cubes)."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from lerobot.cameras.configs import ColorMode
from lerobot.cameras.utils import make_cameras_from_configs
from lerobot.utils.decorators import check_if_already_connected, check_if_not_connected
from lerobot.utils.errors import DeviceAlreadyConnectedError, DeviceNotConnectedError

from ..teleoperator import Teleoperator
from .aruco_cube_tracker import (
    ArucoCubeTracker,
    TrackerFrame,
    rotation_xyz_deg,
    wrap_angle_deg,
)
from .config_bi_aruco_cubes import BiArucoCubesConfig
from .cube_yaw_calibration import load_yaw_calibration

logger = logging.getLogger(__name__)


@dataclass
class _HandState:
    clutch: bool = False
    ref_xyz: np.ndarray | None = None
    ref_rz_deg: float | None = None
    gripper: float = 1.0  # 1=open
    last_delta_xyz: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    last_delta_rz_deg: float = 0.0


def _optional_yaws(path: str | None) -> dict[str, float] | None:
    if not path:
        return None
    yaws = load_yaw_calibration(path)
    logger.info("Loaded cube yaw calibration from %s: %s", path, yaws)
    return yaws


class BiArucoCubes(Teleoperator):
    """Track two ArUco cubes relative to a fixed origin marker.

    Control mapping (table / origin frame, extrinsic XYZ Euler):
      - ``|ry|`` small (flat) → clutch engaged; large ``|ry|`` → disengaged
      - rising edge of clutch re-zeros deltas
      - ``rx`` → continuous gripper in ``[0, 1]`` (flat≈open, tilt→close)
      - while clutched: ``delta_xyz``, ``delta_rz`` from engage pose
    """

    config_class = BiArucoCubesConfig
    name = "bi_aruco_cubes"

    def __init__(self, config: BiArucoCubesConfig):
        super().__init__(config)
        self.config = config
        self.camera = None
        self.tracker = ArucoCubeTracker(
            dictionary_name=config.dictionary_name,
            origin_id=config.origin_id,
            origin_length_m=config.origin_length_m,
            cube_length_m=config.cube_length_m,
            cube_half_size_m=config.cube_half_size_m,
            left_face_ids=dict(config.left_face_ids),
            right_face_ids=dict(config.right_face_ids),
            left_face_yaws_deg=_optional_yaws(config.left_calibration_path),
            right_face_yaws_deg=_optional_yaws(config.right_calibration_path),
            origin_min_side_px=config.origin_min_side_px,
            origin_max_reproj_err_px=config.origin_max_reproj_err_px,
            hold_origin=config.hold_origin,
            cube_max_reproj_err_px=config.cube_max_reproj_err_px,
            max_hold_frames=config.max_hold_frames,
            hold_forever=config.hold_forever,
            enable_optical_flow=config.enable_optical_flow,
            enable_template_match=config.enable_template_match,
            enable_partial_corners=config.enable_partial_corners,
            enable_edge_align=config.enable_edge_align,
            enable_motion_predict=config.enable_motion_predict,
            template_size_px=config.template_size_px,
            template_match_threshold=config.template_match_threshold,
            min_detect_faces=config.min_detect_faces,
            refine_corners_subpix=config.refine_corners_subpix,
            corner_subpix_win=config.corner_subpix_win,
            corner_subpix_max_iter=config.corner_subpix_max_iter,
            corner_subpix_eps=config.corner_subpix_eps,
            trust_decoded_aruco=config.trust_decoded_aruco,
            face_enter_frames=config.face_enter_frames,
            face_exit_frames=config.face_exit_frames,
            pose_trans_mincutoff=config.pose_trans_mincutoff,
            pose_trans_beta=config.pose_trans_beta,
            pose_rot_mincutoff=config.pose_rot_mincutoff,
            pose_rot_beta=config.pose_rot_beta,
            pose_step_trans_m=config.pose_step_trans_m,
            pose_step_rot_deg=config.pose_step_rot_deg,
            track_max_jump_trans_m=config.track_max_jump_trans_m,
            track_max_jump_rot_deg=config.track_max_jump_rot_deg,
            track_max_reproj_err_px=config.track_max_reproj_err_px,
            partial_corner_win=config.partial_corner_win,
            partial_corner_max_dist_px=config.partial_corner_max_dist_px,
            edge_samples_per_edge=config.edge_samples_per_edge,
            edge_search_px=config.edge_search_px,
            edge_grad_min=config.edge_grad_min,
        )
        self._left = _HandState()
        self._right = _HandState()
        self._camera_matrix: np.ndarray | None = None
        self._dist_coeffs = np.asarray(config.dist_coeffs, dtype=np.float64).reshape(-1, 1)
        self._last_frame_bgr: np.ndarray | None = None
        self._last_tracked: TrackerFrame | None = None
        self._last_action: dict[str, Any] = self._zero_action()

    @property
    def action_features(self) -> dict[str, type]:
        return {
            "left_delta_x": float,
            "left_delta_y": float,
            "left_delta_z": float,
            "left_delta_rz": float,
            "left_gripper": float,
            "left_clutch": float,
            "right_delta_x": float,
            "right_delta_y": float,
            "right_delta_z": float,
            "right_delta_rz": float,
            "right_gripper": float,
            "right_clutch": float,
        }

    @property
    def feedback_features(self) -> dict:
        return {}

    @property
    def is_connected(self) -> bool:
        return self.camera is not None and bool(self.camera.is_connected)

    @property
    def is_calibrated(self) -> bool:
        return True

    def calibrate(self) -> None:
        pass

    def configure(self) -> None:
        pass

    def send_feedback(self, feedback: dict[str, float]) -> None:
        raise NotImplementedError

    @check_if_already_connected
    def connect(self, calibrate: bool = True) -> None:
        if self.is_connected:
            raise DeviceAlreadyConnectedError(f"{self} already connected")
        cams = make_cameras_from_configs({"aruco": self.config.camera})
        self.camera = cams["aruco"]
        self.camera.connect(warmup=True)
        self._apply_camera_intrinsics()
        logger.info("%s connected via %s", self, self.camera)

    def _apply_camera_intrinsics(self) -> None:
        """Prefer config overrides, then camera SDK intrinsics (e.g. Orbbec factory)."""
        if (
            self.config.fx is not None
            and self.config.fy is not None
            and self.config.cx is not None
            and self.config.cy is not None
        ):
            self._camera_matrix = np.array(
                [
                    [float(self.config.fx), 0.0, float(self.config.cx)],
                    [0.0, float(self.config.fy), float(self.config.cy)],
                    [0.0, 0.0, 1.0],
                ],
                dtype=np.float64,
            )
            self._dist_coeffs = np.asarray(self.config.dist_coeffs, dtype=np.float64).reshape(-1, 1)
            logger.info(
                "%s using config intrinsics fx=%.1f fy=%.1f cx=%.1f cy=%.1f",
                self,
                self.config.fx,
                self.config.fy,
                self.config.cx,
                self.config.cy,
            )
            return

        getter = getattr(self.camera, "get_intrinsics", None)
        if callable(getter):
            data = getter()
            if data is not None and "camera_matrix" in data:
                self._camera_matrix = np.asarray(data["camera_matrix"], dtype=np.float64)
                if "dist_coeffs" in data:
                    self._dist_coeffs = np.asarray(data["dist_coeffs"], dtype=np.float64).reshape(-1, 1)
                logger.info(
                    "%s using camera SDK intrinsics fx=%.1f fy=%.1f cx=%.1f cy=%.1f",
                    self,
                    float(self._camera_matrix[0, 0]),
                    float(self._camera_matrix[1, 1]),
                    float(self._camera_matrix[0, 2]),
                    float(self._camera_matrix[1, 2]),
                )
                return

        logger.info("%s will estimate intrinsics from frame size on first read", self)

    @check_if_not_connected
    def disconnect(self) -> None:
        if not self.is_connected:
            raise DeviceNotConnectedError(f"{self} is not connected.")
        assert self.camera is not None
        self.camera.disconnect()
        self.camera = None
        self.tracker.clear_held_origin()
        self.tracker.reset_cube_tracks()
        self._last_frame_bgr = None
        self._last_tracked = None
        logger.info("%s disconnected.", self)

    def _ensure_intrinsics(self, frame_bgr: np.ndarray) -> None:
        if self._camera_matrix is not None:
            return
        h, w = frame_bgr.shape[:2]
        fx = float(self.config.fx if self.config.fx is not None else 0.9 * w)
        fy = float(self.config.fy if self.config.fy is not None else 0.9 * w)
        cx = float(self.config.cx if self.config.cx is not None else 0.5 * w)
        cy = float(self.config.cy if self.config.cy is not None else 0.5 * h)
        self._camera_matrix = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
        if self._dist_coeffs is None or self._dist_coeffs.size == 0:
            self._dist_coeffs = np.asarray(self.config.dist_coeffs, dtype=np.float64).reshape(-1, 1)
        logger.info(
            "%s using estimated camera matrix fx=%.1f fy=%.1f cx=%.1f cy=%.1f",
            self,
            fx,
            fy,
            cx,
            cy,
        )

    def _frame_to_bgr(self, frame: np.ndarray) -> np.ndarray:
        color_mode = getattr(self.config.camera, "color_mode", ColorMode.RGB)
        if color_mode == ColorMode.BGR:
            return frame
        # Default LeRobot cameras (orbbec/opencv) often return RGB.
        import cv2

        return cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

    @staticmethod
    def _zero_action() -> dict[str, float]:
        return {
            "left_delta_x": 0.0,
            "left_delta_y": 0.0,
            "left_delta_z": 0.0,
            "left_delta_rz": 0.0,
            "left_gripper": 1.0,
            "left_clutch": 0.0,
            "right_delta_x": 0.0,
            "right_delta_y": 0.0,
            "right_delta_z": 0.0,
            "right_delta_rz": 0.0,
            "right_gripper": 1.0,
            "right_clutch": 0.0,
        }

    def _map_gripper(self, rx_deg: float, state: _HandState) -> float:
        signed = float(self.config.gripper_sign) * float(rx_deg)
        dead = float(self.config.gripper_deadzone_deg)
        span = max(1e-3, float(self.config.gripper_max_deg) - dead)
        # Flat (rx≈0) → open (1); tilt toward +sign → close (0).
        if abs(signed) <= dead:
            target = 1.0
        else:
            amount = min(1.0, (abs(signed) - dead) / span)
            target = 1.0 - amount
        alpha = float(np.clip(self.config.gripper_lpf, 0.0, 1.0))
        state.gripper = (1.0 - alpha) * state.gripper + alpha * target
        return float(np.clip(state.gripper, 0.0, 1.0))

    def _update_clutch(self, ry_deg: float, state: _HandState) -> bool:
        """Engage when relatively flat about Y; disengage when tipped."""
        mag = abs(float(ry_deg))
        engage = float(self.config.clutch_engage_deg)
        disengage = float(self.config.clutch_disengage_deg)
        if disengage < engage:
            engage, disengage = disengage, engage
        if state.clutch:
            if mag > disengage:
                state.clutch = False
        else:
            if mag < engage:
                state.clutch = True
        return state.clutch

    def _update_hand(
        self,
        prefix: str,
        t_table: np.ndarray | None,
        state: _HandState,
        action: dict[str, float],
    ) -> None:
        if t_table is None:
            state.clutch = False
            action[f"{prefix}_delta_x"] = float(state.last_delta_xyz[0])
            action[f"{prefix}_delta_y"] = float(state.last_delta_xyz[1])
            action[f"{prefix}_delta_z"] = float(state.last_delta_xyz[2])
            action[f"{prefix}_delta_rz"] = float(state.last_delta_rz_deg)
            action[f"{prefix}_gripper"] = float(state.gripper)
            action[f"{prefix}_clutch"] = 0.0
            return

        rx, ry, rz = rotation_xyz_deg(t_table[:3, :3])
        xyz = t_table[:3, 3].astype(np.float64)

        was = state.clutch
        clutched = self._update_clutch(ry, state)
        gripper = self._map_gripper(rx, state)

        if clutched and not was:
            state.ref_xyz = xyz.copy()
            state.ref_rz_deg = rz
            state.last_delta_xyz[:] = 0.0
            state.last_delta_rz_deg = 0.0

        if clutched and state.ref_xyz is not None and state.ref_rz_deg is not None:
            # Pose is already One-Euro filtered in the tracker — no secondary delta LPF.
            delta_xyz = (xyz - state.ref_xyz) * float(self.config.position_scale)
            delta_rz = wrap_angle_deg(rz - state.ref_rz_deg) * float(self.config.yaw_scale)
            state.last_delta_xyz = delta_xyz
            state.last_delta_rz_deg = float(delta_rz)
        else:
            # Clutch off: freeze last deltas (consumer should hold EE).
            delta_xyz = state.last_delta_xyz
            delta_rz = state.last_delta_rz_deg

        action[f"{prefix}_delta_x"] = float(delta_xyz[0])
        action[f"{prefix}_delta_y"] = float(delta_xyz[1])
        action[f"{prefix}_delta_z"] = float(delta_xyz[2])
        action[f"{prefix}_delta_rz"] = float(delta_rz)
        action[f"{prefix}_gripper"] = float(gripper)
        action[f"{prefix}_clutch"] = 1.0 if clutched else 0.0

    @check_if_not_connected
    def get_action(self) -> dict[str, float]:
        assert self.camera is not None
        # Prefer short async_read over blocking read(): paces to camera FPS when healthy,
        # but fails fast (~camera_frame_timeout_ms) if the pipeline stalls so callers
        # (e.g. record track worker) can still process pause/reset and keep last targets.
        try:
            frame = self.camera.async_read(timeout_ms=float(self.config.camera_frame_timeout_ms))
        except TimeoutError:
            logger.debug(
                "%s camera frame timeout (%.0f ms); holding last action",
                self,
                float(self.config.camera_frame_timeout_ms),
            )
            return {k: float(v) for k, v in self._last_action.items()}

        frame_bgr = self._frame_to_bgr(frame)
        self._ensure_intrinsics(frame_bgr)
        assert self._camera_matrix is not None

        tracked = self.tracker.detect(frame_bgr, self._camera_matrix, self._dist_coeffs)
        self._last_frame_bgr = frame_bgr
        self._last_tracked = tracked

        action = self._zero_action()
        self._update_hand("left", tracked.left_in_table, self._left, action)
        self._update_hand("right", tracked.right_in_table, self._right, action)
        self._last_action = action
        return action

    def clear_held_origin(self) -> None:
        """Forget locked table origin (call if the camera mount moved)."""
        self.tracker.clear_held_origin()

    def get_viz_frame(self) -> tuple[np.ndarray | None, TrackerFrame | None, dict[str, float]]:
        """Return last BGR frame, tracker result, and action (for debug UIs)."""
        if self._last_frame_bgr is None or self._camera_matrix is None or self._last_tracked is None:
            return None, None, dict(self._last_action)
        vis = self.tracker.draw_axes(
            self._last_frame_bgr,
            self._last_tracked,
            self._camera_matrix,
            self._dist_coeffs,
            axis_length_m=float(self.config.axis_length_m),
        )
        return vis, self._last_tracked, dict(self._last_action)
