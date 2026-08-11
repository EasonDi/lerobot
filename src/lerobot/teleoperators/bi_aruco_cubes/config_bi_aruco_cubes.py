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

from __future__ import annotations

from dataclasses import dataclass, field

from lerobot.cameras.configs import CameraConfig
from lerobot.cameras.orbbec.configuration_orbbec import OrbbecCameraConfig

from ..config import TeleoperatorConfig


def _default_camera() -> CameraConfig:
    # Orbbec Gemini (and other Orbbec) via OrbbecSDK — not V4L2 OpenCV.
    return OrbbecCameraConfig(serial_number="", fps=30, width=640, height=480)


@TeleoperatorConfig.register_subclass("bi_aruco_cubes")
@dataclass
class BiArucoCubesConfig(TeleoperatorConfig):
    """Dual ArUco-cube teleop (table origin + left/right cubes).

    Camera uses the standard LeRobot ``CameraConfig`` registry (``orbbec``, ``opencv``, …).
    For Orbbec Gemini: ``lerobot-find-cameras orbbec`` then set ``camera.serial_number``.
    """

    camera: CameraConfig = field(default_factory=_default_camera)

    # Marker geometry (meters). Must match the printed black-square size.
    dictionary_name: str = "DICT_4X4_50"
    origin_id: int = 0
    origin_length_m: float = 0.06
    # Black ArUco square edge length (meters).
    cube_length_m: float = 0.06
    # Cube center → face distance. Physical cube is 80 mm → half = 40 mm.
    # (Marker is 60 mm centered on each face; ~10 mm quiet zone per side.)
    cube_half_size_m: float | None = 0.04

    left_face_ids: dict[str, int] = field(
        default_factory=lambda: {"+Z": 1, "-Z": 2, "+X": 3, "-X": 4, "+Y": 5, "-Y": 6}
    )
    right_face_ids: dict[str, int] = field(
        default_factory=lambda: {"+Z": 7, "-Z": 8, "+X": 9, "-X": 10, "+Y": 11, "-Y": 12}
    )

    # Optional intrinsics; if unset, approximate from frame size after first read.
    fx: float | None = None
    fy: float | None = None
    cx: float | None = None
    cy: float | None = None
    dist_coeffs: tuple[float, ...] = (0.0, 0.0, 0.0, 0.0, 0.0)

    # Origin hold (fixed camera): lock when clear, reuse when occluded.
    hold_origin: bool = True
    # Looser than early defaults so distant / slightly oblique ID0 can lock.
    origin_min_side_px: float = 25.0
    origin_max_reproj_err_px: float = 5.0

    # Cube anti-occlusion: unified PnP + optical-flow hold + template match.
    cube_max_reproj_err_px: float = 4.0
    max_hold_frames: int = 90  # ~3s at 30fps; ignored when hold_forever=True
    hold_forever: bool = True  # freeze last pose instead of clearing (no fly-away)
    enable_optical_flow: bool = True
    enable_template_match: bool = True
    enable_partial_corners: bool = True
    enable_edge_align: bool = True  # pure-vision cube wireframe ↔ image gradients
    enable_motion_predict: bool = True  # constant-velocity prior for edge/weak init
    template_size_px: int = 96
    template_match_threshold: float = 0.55
    min_detect_faces: int = 1
    # Sub-pixel refine decoded ArUco corners before PnP (reduces box / pose jitter).
    refine_corners_subpix: bool = True
    corner_subpix_win: int = 5  # odd search window (pixels)
    corner_subpix_max_iter: int = 40
    corner_subpix_eps: float = 0.01
    # Decoded ArUco is always accepted as target; One-Euro separates noise from real motion.
    trust_decoded_aruco: bool = True
    # Face lock hysteresis: new face needs N hits; locked face needs M misses to drop.
    # Stops pose jumps when a second face flickers in/out of decode.
    face_enter_frames: int = 3
    face_exit_frames: int = 5
    # One-Euro (Casiez): low cutoff when still, rises with speed → fast follow + low jitter.
    pose_trans_mincutoff: float = 0.8
    pose_trans_beta: float = 12.0
    pose_rot_mincutoff: float = 0.8
    pose_rot_beta: float = 6.0
    # Weak-path only (optical flow / template / edge): step caps + jump reject.
    pose_step_trans_m: float = 0.03
    pose_step_rot_deg: float = 20.0
    track_max_jump_trans_m: float = 0.04
    track_max_jump_rot_deg: float = 25.0
    track_max_reproj_err_px: float = 6.0  # weak-path reprojection gate
    partial_corner_win: int = 15
    partial_corner_max_dist_px: float = 7.0
    edge_samples_per_edge: int = 5
    edge_search_px: int = 6
    edge_grad_min: float = 25.0

    # Optional per-cube face-yaw calibration JSON (from calibrate_cube_yaw.py).
    # If unset, assumes README nominal paste orientation (all yaws = 0).
    left_calibration_path: str | None = None
    right_calibration_path: str | None = None

    # Clutch from table-frame |ry| (degrees), hysteresis.
    # Flat cube (|ry| small) → engaged; large |ry| → disengaged.
    clutch_engage_deg: float = 15.0  # engage when |ry| < this
    clutch_disengage_deg: float = 25.0  # disengage when |ry| > this

    # Gripper from table-frame rx (degrees) → [0, 1] (0=closed, 1=open).
    gripper_deadzone_deg: float = 5.0
    gripper_max_deg: float = 35.0
    gripper_sign: float = 1.0  # flip to -1 if tilt direction feels inverted
    gripper_lpf: float = 0.35  # 0=frozen, 1=no filter

    # Output scales for deltas (meters / degrees → teleop units).
    position_scale: float = 1.0
    yaw_scale: float = 1.0

    # Camera grab in get_action: wait briefly for a new buffered frame (async_read).
    # Avoids Orbbec read() which clears then blocks up to ~10s on stall.
    camera_frame_timeout_ms: float = 100.0

    # Draw / viz helpers
    axis_length_m: float = 0.05
