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

"""Multi-face ArUco cube tracking relative to a fixed table origin marker.

Cube pose pipeline (per hand):
  1) Grounding: unified cube PnP from fully decoded face corners (24-corner model).
     Detected corners are refined with cornerSubPix before PnP / drawing.
  2) Memory: last accepted cube pose; optical-flow / template / partial-corner track.
  3) Partial corners: for undecoded but camera-facing faces, re-detect visible
     corners near pose-predicted locations (helps half-occlusion).
  4) Edge align: snap projected cube wireframe to image gradients (pure vision,
     helps when ArUco is occluded but the cube body is still visible).
  5) Commit: face hysteresis stabilizes which markers enter PnP (avoids A↔A+B
     flicker). Grounding uses prev-pose init. One-Euro on translation + quaternion
     (still → smooth, moving → low lag). Weak track is rate-capped and jump-gated.
  6) Weak track/fuse that jumps too far or has high reproj error → hold instead.
  7) Hold last pose when measurements fail (hold_forever or max_hold_frames).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import time

import cv2
import numpy as np

# Face name → marker id mapping matches examples/aruco_cubes/markers/marker_id_map.json
CUBE_FACE_ORDER: tuple[str, ...] = ("+Z", "-Z", "+X", "-X", "+Y", "-Y")


def _rodrigues_to_matrix(rvec: np.ndarray) -> np.ndarray:
    mat, _ = cv2.Rodrigues(np.asarray(rvec, dtype=np.float64).reshape(3, 1))
    return mat


def _matrix_to_rodrigues(rmat: np.ndarray) -> np.ndarray:
    rvec, _ = cv2.Rodrigues(np.asarray(rmat, dtype=np.float64))
    return rvec.reshape(3)


def _make_t(rmat: np.ndarray, tvec: np.ndarray) -> np.ndarray:
    t = np.eye(4, dtype=np.float64)
    t[:3, :3] = rmat
    t[:3, 3] = np.asarray(tvec, dtype=np.float64).reshape(3)
    return t


def _invert_t(t: np.ndarray) -> np.ndarray:
    r = t[:3, :3]
    p = t[:3, 3]
    out = np.eye(4, dtype=np.float64)
    out[:3, :3] = r.T
    out[:3, 3] = -r.T @ p
    return out


def _yaw_about_marker_z(yaw_deg: float) -> np.ndarray:
    """4x4 rotation about marker +Z (in-plane sticker yaw)."""
    a = np.radians(float(yaw_deg))
    c, s = float(np.cos(a)), float(np.sin(a))
    r = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return _make_t(r, np.zeros(3, dtype=np.float64))


def face_marker_in_cube(face: str, half_size_m: float, yaw_deg: float = 0.0) -> np.ndarray:
    """4x4 ``T_cube_marker``: marker frame → cube frame.

    Nominal paste convention (``yaw_deg=0``, see ``examples/aruco_cubes/README.md``):
      - marker **+Z** = face outward normal
      - marker **+Y** = "up" of the printed label:
          +Z face → cube +Y;  -Z face → cube -Y;  side faces → cube +Z
      - marker **+X** completes a right-handed triad

    ``yaw_deg`` rotates the sticker in-plane about the face outward normal
    (applied in the marker frame before mapping into the cube).
    """
    h = float(half_size_m)
    # Columns of R are marker basis vectors expressed in cube coordinates.
    if face == "+Z":
        r = np.eye(3, dtype=np.float64)  # mx=+X, my=+Y, mz=+Z
        t = np.array([0.0, 0.0, h])
    elif face == "-Z":
        r = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64)
        t = np.array([0.0, 0.0, -h])
    elif face == "+X":
        r = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
        t = np.array([h, 0.0, 0.0])
    elif face == "-X":
        r = np.array([[0.0, 0.0, -1.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
        t = np.array([-h, 0.0, 0.0])
    elif face == "+Y":
        r = np.array([[-1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]], dtype=np.float64)
        t = np.array([0.0, h, 0.0])
    elif face == "-Y":
        r = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]], dtype=np.float64)
        t = np.array([0.0, -h, 0.0])
    else:
        raise ValueError(f"Unknown cube face {face!r}")
    if abs(float(np.linalg.det(r)) - 1.0) > 1e-6:
        raise RuntimeError(f"face {face} rotation not SO(3), det={np.linalg.det(r)}")
    t_nominal = _make_t(r, t)
    if abs(float(yaw_deg)) < 1e-9:
        return t_nominal
    return t_nominal @ _yaw_about_marker_z(yaw_deg)


def wrap_angle_deg(angle: float) -> float:
    return float((angle + 180.0) % 360.0 - 180.0)


def rotation_xyz_deg(rmat: np.ndarray) -> tuple[float, float, float]:
    """Extrinsic XYZ Euler degrees (table-fixed axes), matching scipy ``xyz``."""
    r = np.asarray(rmat, dtype=np.float64).reshape(3, 3)
    # sy = sqrt(r00^2 + r10^2) for xyz extrinsic / rpy-like
    sy = float(np.sqrt(r[0, 0] * r[0, 0] + r[1, 0] * r[1, 0]))
    singular = sy < 1e-6
    if not singular:
        rx = np.degrees(np.arctan2(r[2, 1], r[2, 2]))
        ry = np.degrees(np.arctan2(-r[2, 0], sy))
        rz = np.degrees(np.arctan2(r[1, 0], r[0, 0]))
    else:
        rx = np.degrees(np.arctan2(-r[1, 2], r[1, 1]))
        ry = np.degrees(np.arctan2(-r[2, 0], sy))
        rz = 0.0
    return float(rx), float(ry), float(rz)


def _marker_object_points(length_m: float) -> np.ndarray:
    """ArUco corner order matches OpenCV detectMarkers (TL, TR, BR, BL)."""
    half = float(length_m) / 2.0
    return np.array(
        [
            [-half, half, 0.0],
            [half, half, 0.0],
            [half, -half, 0.0],
            [-half, -half, 0.0],
        ],
        dtype=np.float64,
    )


def _mean_side_px(corners: np.ndarray) -> float:
    pts = np.asarray(corners, dtype=np.float64).reshape(4, 2)
    sides = [float(np.linalg.norm(pts[(i + 1) % 4] - pts[i])) for i in range(4)]
    return float(np.mean(sides))


def refine_aruco_corners_subpix(
    gray: np.ndarray,
    corners: list | tuple | None,
    *,
    win: int = 5,
    max_iter: int = 40,
    epsilon: float = 0.01,
) -> list | None:
    """Sub-pixel refine each ArUco quad via ``cv2.cornerSubPix`` (copy, not in-place on input)."""
    if corners is None or len(corners) == 0:
        return corners
    half = max(1, int(win) // 2)
    criteria = (
        cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
        int(max_iter),
        float(epsilon),
    )
    refined: list[np.ndarray] = []
    for c in corners:
        raw = np.asarray(c)
        pts = raw.astype(np.float32).reshape(-1, 1, 2).copy()
        cv2.cornerSubPix(gray, pts, (half, half), (-1, -1), criteria)
        if raw.ndim == 3 and raw.shape[0] == 1:
            refined.append(pts.reshape(1, -1, 2))
        elif raw.ndim == 3 and raw.shape[1] == 1:
            refined.append(pts.reshape(-1, 1, 2))
        else:
            refined.append(pts.reshape(1, -1, 2))
    return refined


def estimate_marker_pose(
    corners: np.ndarray,
    length_m: float,
    camera_matrix: np.ndarray,
    dist_coeffs: np.ndarray,
) -> tuple[np.ndarray, float] | tuple[None, None]:
    """Return ``(T_cam_marker, mean_reproj_err_px)`` or ``(None, None)``."""
    obj = _marker_object_points(length_m)
    img = np.asarray(corners, dtype=np.float64).reshape(4, 2)
    ok, rvec, tvec = cv2.solvePnP(
        obj,
        img,
        camera_matrix,
        dist_coeffs,
        flags=cv2.SOLVEPNP_IPPE_SQUARE,
    )
    if not ok:
        ok, rvec, tvec = cv2.solvePnP(obj, img, camera_matrix, dist_coeffs)
    if not ok:
        return None, None
    proj, _ = cv2.projectPoints(obj, rvec, tvec, camera_matrix, dist_coeffs)
    err = float(np.mean(np.linalg.norm(proj.reshape(4, 2) - img, axis=1)))
    return _make_t(_rodrigues_to_matrix(rvec), tvec.reshape(3)), err


def build_cube_corner_model(
    face_ids: dict[str, int],
    *,
    cube_length_m: float,
    half_size_m: float,
    face_yaws_deg: dict[str, float] | None = None,
) -> tuple[np.ndarray, np.ndarray, list[tuple[str, int, int]]]:
    """Return ``(obj_xyz[24,3], face_normals[6,3], meta)`` in cube frame.

    ``meta[i] = (face, marker_id, corner_idx)`` aligned with rows of ``obj_xyz``.
    ``face_yaws_deg`` optional per-face in-plane sticker twist (degrees).
    """
    yaws = face_yaws_deg or {}
    local = _marker_object_points(cube_length_m)
    objs: list[np.ndarray] = []
    normals: list[np.ndarray] = []
    meta: list[tuple[str, int, int]] = []
    for face in CUBE_FACE_ORDER:
        mid = int(face_ids[face])
        t_cm = face_marker_in_cube(face, half_size_m, yaw_deg=float(yaws.get(face, 0.0)))
        for k in range(4):
            p = t_cm @ np.array([local[k, 0], local[k, 1], local[k, 2], 1.0])
            objs.append(p[:3])
            meta.append((face, mid, k))
        normals.append(t_cm[:3, 2].copy())  # marker +Z = face outward
    return np.stack(objs, axis=0), np.stack(normals, axis=0), meta


def solve_cube_pnp(
    obj_pts: np.ndarray,
    img_pts: np.ndarray,
    camera_matrix: np.ndarray,
    dist_coeffs: np.ndarray,
    *,
    max_reproj_err_px: float | None = None,
    init_pose: np.ndarray | None = None,
) -> tuple[np.ndarray, float] | tuple[None, None]:
    """PnP for cube corners. OpenCV 4.13+ ITERATIVE needs ≥6 points; use EPNP/SQPNP for 4–5."""
    if len(obj_pts) < 4:
        return None, None
    obj = np.asarray(obj_pts, dtype=np.float64).reshape(-1, 3)
    img = np.asarray(img_pts, dtype=np.float64).reshape(-1, 2)
    n = int(obj.shape[0])

    if init_pose is not None and n >= 4:
        rvec = _matrix_to_rodrigues(init_pose[:3, :3]).reshape(3, 1)
        tvec = init_pose[:3, 3].reshape(3, 1)
        try:
            ok, rvec, tvec = cv2.solvePnP(
                obj,
                img,
                camera_matrix,
                dist_coeffs,
                rvec,
                tvec,
                useExtrinsicGuess=True,
                flags=cv2.SOLVEPNP_ITERATIVE if n >= 6 else cv2.SOLVEPNP_EPNP,
            )
        except cv2.error:
            ok = False
        if ok:
            proj, _ = cv2.projectPoints(obj, rvec, tvec, camera_matrix, dist_coeffs)
            err = float(np.mean(np.linalg.norm(proj.reshape(-1, 2) - img, axis=1)))
            if max_reproj_err_px is None or err <= max_reproj_err_px:
                return _make_t(_rodrigues_to_matrix(rvec), tvec.reshape(3)), err

    if n >= 6:
        flag_list = [cv2.SOLVEPNP_ITERATIVE, cv2.SOLVEPNP_EPNP]
    else:
        flag_list = []
        if hasattr(cv2, "SOLVEPNP_SQPNP"):
            flag_list.append(cv2.SOLVEPNP_SQPNP)
        flag_list.append(cv2.SOLVEPNP_EPNP)

    rvec = tvec = None
    ok = False
    for flags in flag_list:
        try:
            ok, rvec, tvec = cv2.solvePnP(obj, img, camera_matrix, dist_coeffs, flags=flags)
        except cv2.error:
            ok = False
        if ok:
            break
    if not ok or rvec is None or tvec is None:
        return None, None

    proj, _ = cv2.projectPoints(obj, rvec, tvec, camera_matrix, dist_coeffs)
    err = float(np.mean(np.linalg.norm(proj.reshape(-1, 2) - img, axis=1)))
    if max_reproj_err_px is not None and err > max_reproj_err_px:
        return None, None
    return _make_t(_rodrigues_to_matrix(rvec), tvec.reshape(3)), err


def _cube_wireframe(half_size_m: float) -> tuple[np.ndarray, list[tuple[int, int]], list[tuple[str, str]]]:
    """Axis-aligned cube vertices, 12 edges, and the two faces each edge belongs to."""
    h = float(half_size_m)
    # Index = bit0:x+ , bit1:y+ , bit2:z+
    verts = np.array(
        [[h if (i & 1) else -h, h if (i & 2) else -h, h if (i & 4) else -h] for i in range(8)],
        dtype=np.float64,
    )
    edges: list[tuple[int, int]] = []
    edge_faces: list[tuple[str, str]] = []
    # Differ by one bit ⇒ edge; faces are the two axes that stay constant? Actually
    # faces adjacent to an edge are the two coordinates that are *fixed* at ±h on both ends.
    face_by_axis_sign = {
        (0, 1): "+X",
        (0, -1): "-X",
        (1, 1): "+Y",
        (1, -1): "-Y",
        (2, 1): "+Z",
        (2, -1): "-Z",
    }
    for i in range(8):
        for bit in range(3):
            j = i ^ (1 << bit)
            if j < i:
                continue
            edges.append((i, j))
            faces: list[str] = []
            for axis in range(3):
                if axis == bit:
                    continue
                sign = 1 if (i & (1 << axis)) else -1
                faces.append(face_by_axis_sign[(axis, sign)])
            edge_faces.append((faces[0], faces[1]))
    return verts, edges, edge_faces


def _pose_translation_m(t_a: np.ndarray, t_b: np.ndarray) -> float:
    return float(np.linalg.norm(t_b[:3, 3] - t_a[:3, 3]))


def _pose_rotation_deg(t_a: np.ndarray, t_b: np.ndarray) -> float:
    r = t_a[:3, :3].T @ t_b[:3, :3]
    rvec = _matrix_to_rodrigues(r)
    return float(np.degrees(np.linalg.norm(rvec)))


def blend_poses(t_from: np.ndarray, t_to: np.ndarray, alpha: float) -> np.ndarray:
    """Interpolate SE(3): alpha=0 keeps ``t_from``, alpha=1 reaches ``t_to``."""
    a = float(np.clip(alpha, 0.0, 1.0))
    if a <= 0.0:
        return t_from.copy()
    if a >= 1.0:
        return t_to.copy()
    t = (1.0 - a) * t_from[:3, 3] + a * t_to[:3, 3]
    r_delta = t_from[:3, :3].T @ t_to[:3, :3]
    rvec = _matrix_to_rodrigues(r_delta) * a
    r = t_from[:3, :3] @ _rodrigues_to_matrix(rvec)
    return _make_t(r, t)


def cap_pose_step(
    t_from: np.ndarray,
    t_to: np.ndarray,
    *,
    max_trans_m: float,
    max_rot_deg: float,
) -> np.ndarray:
    """Move toward ``t_to`` at most ``max_trans_m`` / ``max_rot_deg`` this frame (constant-speed cap)."""
    dist = _pose_translation_m(t_from, t_to)
    ang = _pose_rotation_deg(t_from, t_to)
    if dist <= float(max_trans_m) and ang <= float(max_rot_deg):
        return t_to.copy()
    alpha_t = 1.0 if dist <= 1e-9 else min(1.0, float(max_trans_m) / dist)
    alpha_r = 1.0 if ang <= 1e-6 else min(1.0, float(max_rot_deg) / ang)
    # Shared alpha keeps SE(3) path consistent; rate is limited by the slower axis.
    return blend_poses(t_from, t_to, min(alpha_t, alpha_r))


@dataclass
class DetectedPose:
    t_cam: np.ndarray  # 4x4
    marker_ids: list[int] = field(default_factory=list)
    reproj_err_px: float | None = None
    side_px: float | None = None
    # detect | track | hold | fuse | edge | none
    source: str = "detect"
    frames_since_grounding: int | None = None
    # Rolling RMS of frame-to-frame motion (raw PnP target vs filtered memory).
    jitter_trans_raw_mm: float | None = None
    jitter_trans_filt_mm: float | None = None
    jitter_rot_raw_deg: float | None = None
    jitter_rot_filt_deg: float | None = None
    n_ground_faces: int | None = None


class _OneEuroFilter:
    """1-D One Euro Filter (Casiez et al.) for smoothing noisy signals."""

    def __init__(self, min_cutoff: float = 1.0, beta: float = 0.0, d_cutoff: float = 1.0):
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self._x_prev: float | None = None
        self._dx_prev: float = 0.0
        self._t_prev: float | None = None

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        tau = 1.0 / (2.0 * np.pi * max(1e-6, cutoff))
        return 1.0 / (1.0 + tau / max(1e-6, dt))

    def reset(self) -> None:
        self._x_prev = None
        self._dx_prev = 0.0
        self._t_prev = None

    def filter(self, x: float, t: float) -> float:
        if self._x_prev is None or self._t_prev is None:
            self._x_prev = float(x)
            self._t_prev = float(t)
            self._dx_prev = 0.0
            return float(x)
        dt = max(1e-4, float(t) - float(self._t_prev))
        dx = (float(x) - self._x_prev) / dt
        ad = self._alpha(self.d_cutoff, dt)
        edx = ad * dx + (1.0 - ad) * self._dx_prev
        cutoff = self.min_cutoff + self.beta * abs(edx)
        a = self._alpha(cutoff, dt)
        x_hat = a * float(x) + (1.0 - a) * self._x_prev
        self._x_prev = x_hat
        self._dx_prev = edx
        self._t_prev = float(t)
        return x_hat


class _OneEuroVec3:
    def __init__(self, min_cutoff: float = 1.0, beta: float = 0.007, d_cutoff: float = 1.0):
        self._axes = [_OneEuroFilter(min_cutoff, beta, d_cutoff) for _ in range(3)]

    def reset(self) -> None:
        for f in self._axes:
            f.reset()

    def filter(self, v: np.ndarray, t: float) -> np.ndarray:
        out = np.empty(3, dtype=np.float64)
        for i in range(3):
            out[i] = self._axes[i].filter(float(v[i]), t)
        return out


class _OneEuroQuat:
    """One-Euro on a continuous quaternion (hemisphere-aligned, then renormalized)."""

    def __init__(self, min_cutoff: float = 1.0, beta: float = 0.007, d_cutoff: float = 1.0):
        self._axes = [_OneEuroFilter(min_cutoff, beta, d_cutoff) for _ in range(4)]
        self._q_prev: np.ndarray | None = None

    def reset(self) -> None:
        for f in self._axes:
            f.reset()
        self._q_prev = None

    def filter(self, q: np.ndarray, t: float) -> np.ndarray:
        q = np.asarray(q, dtype=np.float64).reshape(4)
        n = float(np.linalg.norm(q))
        if n < 1e-12:
            q = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        else:
            q = q / n
        if self._q_prev is not None and float(np.dot(q, self._q_prev)) < 0.0:
            q = -q
        out = np.empty(4, dtype=np.float64)
        for i in range(4):
            out[i] = self._axes[i].filter(float(q[i]), t)
        n = float(np.linalg.norm(out))
        if n < 1e-12:
            out = self._q_prev.copy() if self._q_prev is not None else q
        else:
            out = out / n
        self._q_prev = out.copy()
        return out


def _rotation_to_quat(rmat: np.ndarray) -> np.ndarray:
    """Rotation matrix → unit quaternion (w, x, y, z)."""
    m = np.asarray(rmat, dtype=np.float64).reshape(3, 3)
    t = float(np.trace(m))
    if t > 0.0:
        s = np.sqrt(t + 1.0) * 2.0
        w = 0.25 * s
        x = (m[2, 1] - m[1, 2]) / s
        y = (m[0, 2] - m[2, 0]) / s
        z = (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
        w = (m[2, 1] - m[1, 2]) / s
        x = 0.25 * s
        y = (m[0, 1] + m[1, 0]) / s
        z = (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
        w = (m[0, 2] - m[2, 0]) / s
        x = (m[0, 1] + m[1, 0]) / s
        y = 0.25 * s
        z = (m[1, 2] + m[2, 1]) / s
    else:
        s = np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
        w = (m[1, 0] - m[0, 1]) / s
        x = (m[0, 2] + m[2, 0]) / s
        y = (m[1, 2] + m[2, 1]) / s
        z = 0.25 * s
    q = np.array([w, x, y, z], dtype=np.float64)
    return q / max(1e-12, float(np.linalg.norm(q)))


def _quat_to_rotation(q: np.ndarray) -> np.ndarray:
    """Unit quaternion (w, x, y, z) → rotation matrix."""
    w, x, y, z = np.asarray(q, dtype=np.float64).reshape(4)
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


class _RollingRms:
    def __init__(self, window: int = 30):
        self.window = int(window)
        self._buf: list[float] = []

    def reset(self) -> None:
        self._buf.clear()

    def push(self, value: float) -> float:
        self._buf.append(float(value))
        if len(self._buf) > self.window:
            self._buf.pop(0)
        if not self._buf:
            return 0.0
        arr = np.asarray(self._buf, dtype=np.float64)
        return float(np.sqrt(np.mean(arr * arr)))


@dataclass
class TrackerFrame:
    origin: DetectedPose | None = None
    left: DetectedPose | None = None
    right: DetectedPose | None = None
    left_in_table: np.ndarray | None = None
    right_in_table: np.ndarray | None = None
    corners: np.ndarray | None = None
    ids: np.ndarray | None = None
    origin_source: str = "none"
    left_source: str = "none"
    right_source: str = "none"


@dataclass
class _CubeHandState:
    name: str
    face_ids: dict[str, int]
    id_to_face: dict[int, str]
    obj_xyz: np.ndarray
    face_normals: np.ndarray
    meta: list[tuple[str, int, int]]
    face_yaws_deg: dict[str, float] = field(default_factory=dict)
    templates: dict[int, np.ndarray] = field(default_factory=dict)
    # Temporal memory: last accepted cube pose + gray for LK; age = frames since update.
    prev_gray: np.ndarray | None = None
    prev_t: np.ndarray | None = None  # memory pose T_cam_cube
    motion_delta: np.ndarray | None = None  # last cam-frame step: T_k @ inv(T_{k-1})
    age: int = 0
    frames_since_grounding: int = 10**9
    # Face hysteresis: require consecutive hits to lock a face into grounding PnP.
    locked_faces: set[str] = field(default_factory=set)
    face_hit: dict[str, int] = field(default_factory=dict)
    face_miss: dict[str, int] = field(default_factory=dict)
    # Smoothing + jitter stats (filled by tracker).
    trans_filter: _OneEuroVec3 | None = None
    rot_filter: _OneEuroQuat | None = None
    last_raw_t: np.ndarray | None = None
    jitter_trans_raw: _RollingRms = field(default_factory=lambda: _RollingRms(30))
    jitter_trans_filt: _RollingRms = field(default_factory=lambda: _RollingRms(30))
    jitter_rot_raw: _RollingRms = field(default_factory=lambda: _RollingRms(30))
    jitter_rot_filt: _RollingRms = field(default_factory=lambda: _RollingRms(30))


def _normalize_face_yaws(face_yaws_deg: dict[str, float] | None) -> dict[str, float]:
    out = {f: 0.0 for f in CUBE_FACE_ORDER}
    if face_yaws_deg:
        for face, yaw in face_yaws_deg.items():
            if face not in out:
                raise ValueError(f"Unknown cube face in yaws: {face!r}")
            out[face] = float(yaw)
    return out


class ArucoCubeTracker:
    def __init__(
        self,
        *,
        dictionary_name: str = "DICT_4X4_50",
        origin_id: int = 0,
        origin_length_m: float = 0.06,
        cube_length_m: float = 0.06,
        cube_half_size_m: float | None = 0.04,
        left_face_ids: dict[str, int] | None = None,
        right_face_ids: dict[str, int] | None = None,
        left_face_yaws_deg: dict[str, float] | None = None,
        right_face_yaws_deg: dict[str, float] | None = None,
        origin_min_side_px: float = 40.0,
        origin_max_reproj_err_px: float = 3.0,
        hold_origin: bool = True,
        cube_max_reproj_err_px: float = 4.0,
        max_hold_frames: int = 90,
        hold_forever: bool = True,
        enable_optical_flow: bool = True,
        enable_template_match: bool = True,
        enable_partial_corners: bool = True,
        enable_edge_align: bool = True,
        enable_motion_predict: bool = True,
        template_size_px: int = 96,
        template_match_threshold: float = 0.55,
        min_detect_faces: int = 1,
        refine_corners_subpix: bool = True,
        corner_subpix_win: int = 5,
        corner_subpix_max_iter: int = 40,
        corner_subpix_eps: float = 0.01,
        trust_decoded_aruco: bool = True,
        # Face lock hysteresis (frames): enter slow, exit slow → stop A↔A+B flicker.
        face_enter_frames: int = 3,
        face_exit_frames: int = 5,
        # One-Euro: low cutoff when still, rises with speed (meters / dimensionless quat).
        pose_trans_mincutoff: float = 0.8,
        pose_trans_beta: float = 12.0,
        pose_rot_mincutoff: float = 0.8,
        pose_rot_beta: float = 6.0,
        # Weak-path only: per-frame caps + jump gates (prefer hold over fly).
        pose_step_trans_m: float = 0.03,
        pose_step_rot_deg: float = 20.0,
        track_max_jump_trans_m: float = 0.04,
        track_max_jump_rot_deg: float = 25.0,
        track_max_reproj_err_px: float = 6.0,
        partial_corner_win: int = 15,
        partial_corner_max_dist_px: float = 7.0,
        edge_samples_per_edge: int = 5,
        edge_search_px: int = 6,
        edge_grad_min: float = 25.0,
    ):
        if not hasattr(cv2, "aruco"):
            raise ImportError("cv2.aruco is required (install opencv-contrib-python).")

        dict_id = getattr(cv2.aruco, dictionary_name, None)
        if dict_id is None:
            raise ValueError(f"Unknown ArUco dictionary {dictionary_name!r}")
        self.dictionary = cv2.aruco.getPredefinedDictionary(dict_id)
        self.detector_params = cv2.aruco.DetectorParameters()
        if hasattr(cv2.aruco, "ArucoDetector"):
            self._detector = cv2.aruco.ArucoDetector(self.dictionary, self.detector_params)
        else:
            self._detector = None

        self.origin_id = int(origin_id)
        self.origin_length_m = float(origin_length_m)
        self.cube_length_m = float(cube_length_m)
        self.cube_half_size_m = float(cube_half_size_m if cube_half_size_m is not None else cube_length_m / 2.0)
        self.origin_min_side_px = float(origin_min_side_px)
        self.origin_max_reproj_err_px = float(origin_max_reproj_err_px)
        self.hold_origin = bool(hold_origin)
        self.cube_max_reproj_err_px = float(cube_max_reproj_err_px)
        self.max_hold_frames = int(max_hold_frames)
        self.hold_forever = bool(hold_forever)
        self.enable_optical_flow = bool(enable_optical_flow)
        self.enable_template_match = bool(enable_template_match)
        self.enable_partial_corners = bool(enable_partial_corners)
        self.enable_edge_align = bool(enable_edge_align)
        self.enable_motion_predict = bool(enable_motion_predict)
        self.template_size_px = int(template_size_px)
        self.template_match_threshold = float(template_match_threshold)
        self.min_detect_faces = int(min_detect_faces)
        self.refine_corners_subpix = bool(refine_corners_subpix)
        self.corner_subpix_win = max(3, int(corner_subpix_win) | 1)
        self.corner_subpix_max_iter = max(1, int(corner_subpix_max_iter))
        self.corner_subpix_eps = float(corner_subpix_eps)
        self.trust_decoded_aruco = bool(trust_decoded_aruco)
        self.face_enter_frames = max(1, int(face_enter_frames))
        self.face_exit_frames = max(1, int(face_exit_frames))
        self.pose_trans_mincutoff = float(pose_trans_mincutoff)
        self.pose_trans_beta = float(pose_trans_beta)
        self.pose_rot_mincutoff = float(pose_rot_mincutoff)
        self.pose_rot_beta = float(pose_rot_beta)
        self.pose_step_trans_m = float(pose_step_trans_m)
        self.pose_step_rot_deg = float(pose_step_rot_deg)
        self.track_max_jump_trans_m = float(track_max_jump_trans_m)
        self.track_max_jump_rot_deg = float(track_max_jump_rot_deg)
        self.track_max_reproj_err_px = float(track_max_reproj_err_px)
        self.partial_corner_win = int(partial_corner_win)
        self.partial_corner_max_dist_px = float(partial_corner_max_dist_px)
        self.edge_samples_per_edge = int(edge_samples_per_edge)
        self.edge_search_px = int(edge_search_px)
        self.edge_grad_min = float(edge_grad_min)

        self._wire_verts, self._wire_edges, self._wire_edge_faces = _cube_wireframe(self.cube_half_size_m)
        self._face_normal_lookup = {
            "+X": np.array([1.0, 0.0, 0.0], dtype=np.float64),
            "-X": np.array([-1.0, 0.0, 0.0], dtype=np.float64),
            "+Y": np.array([0.0, 1.0, 0.0], dtype=np.float64),
            "-Y": np.array([0.0, -1.0, 0.0], dtype=np.float64),
            "+Z": np.array([0.0, 0.0, 1.0], dtype=np.float64),
            "-Z": np.array([0.0, 0.0, -1.0], dtype=np.float64),
        }
        left_face_ids = left_face_ids or {f: i for f, i in zip(CUBE_FACE_ORDER, range(1, 7), strict=True)}
        right_face_ids = right_face_ids or {f: i for f, i in zip(CUBE_FACE_ORDER, range(7, 13), strict=True)}
        self.left_face_ids = dict(left_face_ids)
        self.right_face_ids = dict(right_face_ids)
        self.left_face_yaws_deg = _normalize_face_yaws(left_face_yaws_deg)
        self.right_face_yaws_deg = _normalize_face_yaws(right_face_yaws_deg)

        self._id_to_length = {self.origin_id: self.origin_length_m}
        for mid in self.left_face_ids.values():
            self._id_to_length[int(mid)] = self.cube_length_m
        for mid in self.right_face_ids.values():
            self._id_to_length[int(mid)] = self.cube_length_m

        self._held_origin: DetectedPose | None = None
        self._left = self._make_hand("left", self.left_face_ids, self.left_face_yaws_deg)
        self._right = self._make_hand("right", self.right_face_ids, self.right_face_yaws_deg)

        self._lk_params = dict(
            winSize=(21, 21),
            maxLevel=3,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
        )

    def _make_hand(
        self,
        name: str,
        face_ids: dict[str, int],
        face_yaws_deg: dict[str, float] | None = None,
    ) -> _CubeHandState:
        yaws = _normalize_face_yaws(face_yaws_deg)
        obj, normals, meta = build_cube_corner_model(
            face_ids,
            cube_length_m=self.cube_length_m,
            half_size_m=self.cube_half_size_m,
            face_yaws_deg=yaws,
        )
        templates: dict[int, np.ndarray] = {}
        if self.enable_template_match:
            for mid in face_ids.values():
                if hasattr(cv2.aruco, "generateImageMarker"):
                    img = cv2.aruco.generateImageMarker(self.dictionary, int(mid), self.template_size_px)
                else:
                    img = np.zeros((self.template_size_px, self.template_size_px), dtype=np.uint8)
                    cv2.aruco.drawMarker(self.dictionary, int(mid), self.template_size_px, img, 1)
                templates[int(mid)] = img
        return _CubeHandState(
            name=name,
            face_ids=dict(face_ids),
            id_to_face={int(v): k for k, v in face_ids.items()},
            obj_xyz=obj,
            face_normals=normals,
            meta=meta,
            face_yaws_deg=yaws,
            templates=templates,
        )

    def set_face_yaws(self, hand: str, face_yaws_deg: dict[str, float]) -> None:
        """Rebuild one hand's 24-corner model from calibrated per-face yaws."""
        yaws = _normalize_face_yaws(face_yaws_deg)
        if hand == "left":
            self.left_face_yaws_deg = yaws
            self._left = self._make_hand("left", self.left_face_ids, yaws)
        elif hand == "right":
            self.right_face_yaws_deg = yaws
            self._right = self._make_hand("right", self.right_face_ids, yaws)
        else:
            raise ValueError(f"hand must be 'left' or 'right', got {hand!r}")

    def clear_held_origin(self) -> None:
        self._held_origin = None

    def reset_cube_tracks(self) -> None:
        for hand in (self._left, self._right):
            hand.prev_gray = None
            hand.prev_t = None
            hand.motion_delta = None
            hand.age = 0
            hand.frames_since_grounding = 10**9
            hand.last_raw_t = None
            hand.locked_faces.clear()
            hand.face_hit.clear()
            hand.face_miss.clear()
            if hand.trans_filter is not None:
                hand.trans_filter.reset()
            if hand.rot_filter is not None:
                hand.rot_filter.reset()
            hand.jitter_trans_raw.reset()
            hand.jitter_trans_filt.reset()
            hand.jitter_rot_raw.reset()
            hand.jitter_rot_filt.reset()

    def _ensure_hand_filters(self, hand: _CubeHandState) -> None:
        if hand.trans_filter is None:
            hand.trans_filter = _OneEuroVec3(self.pose_trans_mincutoff, self.pose_trans_beta)
        if hand.rot_filter is None:
            hand.rot_filter = _OneEuroQuat(self.pose_rot_mincutoff, self.pose_rot_beta)

    def _filter_target_pose(self, hand: _CubeHandState, target: np.ndarray, now: float) -> np.ndarray:
        """Adaptive One-Euro on translation + quaternion (fast when moving, smooth when still)."""
        self._ensure_hand_filters(hand)
        assert hand.trans_filter is not None and hand.rot_filter is not None
        t_f = hand.trans_filter.filter(target[:3, 3], now)
        q_f = hand.rot_filter.filter(_rotation_to_quat(target[:3, :3]), now)
        return _make_t(_quat_to_rotation(q_f), t_f)

    def _update_jitter(
        self,
        hand: _CubeHandState,
        raw_t: np.ndarray,
        filt_t: np.ndarray,
    ) -> tuple[float, float, float, float]:
        if hand.last_raw_t is not None:
            jtr = hand.jitter_trans_raw.push(_pose_translation_m(hand.last_raw_t, raw_t) * 1000.0)
            jrr = hand.jitter_rot_raw.push(_pose_rotation_deg(hand.last_raw_t, raw_t))
        else:
            jtr = hand.jitter_trans_raw.push(0.0)
            jrr = hand.jitter_rot_raw.push(0.0)
        if hand.prev_t is not None:
            jtf = hand.jitter_trans_filt.push(_pose_translation_m(hand.prev_t, filt_t) * 1000.0)
            jrf = hand.jitter_rot_filt.push(_pose_rotation_deg(hand.prev_t, filt_t))
        else:
            jtf = hand.jitter_trans_filt.push(0.0)
            jrf = hand.jitter_rot_filt.push(0.0)
        hand.last_raw_t = raw_t.copy()
        return jtr, jtf, jrr, jrf

    def _commit_memory(
        self,
        hand: _CubeHandState,
        target: np.ndarray,
        *,
        gray: np.ndarray,
        grounded: bool,
        n_ground_faces: int,
        source: str,
        err: float | None,
        used_ids: list[int],
    ) -> DetectedPose:
        """One-Euro filter; grounded accepts filtered pose; weak path is rate-capped."""
        now = time.perf_counter()
        raw_target = target
        filtered_target = self._filter_target_pose(hand, target, now)

        if hand.prev_t is None or grounded:
            # Adaptive filter already separates noise vs real motion — no rate cap.
            accepted = filtered_target.copy()
        else:
            accepted = cap_pose_step(
                hand.prev_t,
                filtered_target,
                max_trans_m=0.75 * self.pose_step_trans_m,
                max_rot_deg=0.75 * self.pose_step_rot_deg,
            )
        if hand.prev_t is None:
            hand.motion_delta = None
        else:
            hand.motion_delta = accepted @ _invert_t(hand.prev_t)

        jtr, jtf, jrr, jrf = self._update_jitter(hand, raw_target, accepted)

        hand.prev_t = accepted
        hand.prev_gray = gray.copy()
        hand.age = 0
        if grounded:
            hand.frames_since_grounding = 0
        else:
            hand.frames_since_grounding = min(hand.frames_since_grounding + 1, 10**9)
        return DetectedPose(
            t_cam=accepted.copy(),
            marker_ids=sorted(set(used_ids)),
            reproj_err_px=err,
            source=source,
            frames_since_grounding=hand.frames_since_grounding,
            jitter_trans_raw_mm=jtr,
            jitter_trans_filt_mm=jtf,
            jitter_rot_raw_deg=jrr,
            jitter_rot_filt_deg=jrf,
            n_ground_faces=int(n_ground_faces),
        )

    @property
    def has_held_origin(self) -> bool:
        return self._held_origin is not None

    def _origin_quality_ok(self, side_px: float, reproj_err_px: float) -> bool:
        return side_px >= self.origin_min_side_px and reproj_err_px <= self.origin_max_reproj_err_px

    def _resolve_origin(
        self,
        live: DetectedPose | None,
        *,
        quality_ok: bool,
    ) -> tuple[DetectedPose | None, str]:
        if live is not None and quality_ok:
            self._held_origin = DetectedPose(
                t_cam=live.t_cam.copy(),
                marker_ids=list(live.marker_ids),
                reproj_err_px=live.reproj_err_px,
                side_px=live.side_px,
                source="detect",
            )
            return self._held_origin, "live"
        if self.hold_origin and self._held_origin is not None:
            return self._held_origin, "held"
        return None, "none"

    def _fill_table_poses(self, out: TrackerFrame) -> None:
        if out.origin is None:
            return
        t_table_cam = _invert_t(out.origin.t_cam)
        if out.left is not None:
            out.left_in_table = t_table_cam @ out.left.t_cam
        if out.right is not None:
            out.right_in_table = t_table_cam @ out.right.t_cam

    def _visible_corner_mask(self, hand: _CubeHandState, t_cam: np.ndarray) -> np.ndarray:
        """Keep corners whose face normal points somewhat toward the camera."""
        r_c = t_cam[:3, :3]
        cam_z = np.array([0.0, 0.0, 1.0])
        mask = np.zeros(len(hand.meta), dtype=bool)
        for face_i, face in enumerate(CUBE_FACE_ORDER):
            n_cam = r_c @ hand.face_normals[face_i]
            # Outward normal dotted with camera forward; facing camera ⇒ negative z component.
            if float(n_cam[2]) < -0.05:
                for j, (f, _, _) in enumerate(hand.meta):
                    if f == face:
                        mask[j] = True
        if not np.any(mask):
            mask[:] = True
        return mask

    def _collect_detect_correspondences(
        self,
        hand: _CubeHandState,
        id_to_corners: dict[int, np.ndarray],
        *,
        only_faces: set[str] | None = None,
    ) -> tuple[list[np.ndarray], list[np.ndarray], list[int], set[str]]:
        objs: list[np.ndarray] = []
        imgs: list[np.ndarray] = []
        used_ids: list[int] = []
        used_faces: set[str] = set()
        for mid, face in hand.id_to_face.items():
            if mid not in id_to_corners:
                continue
            if only_faces is not None and face not in only_faces:
                continue
            corners = np.asarray(id_to_corners[mid], dtype=np.float64).reshape(4, 2)
            for j, (f, m, k) in enumerate(hand.meta):
                if m == mid and f == face:
                    objs.append(hand.obj_xyz[j])
                    imgs.append(corners[k])
            used_ids.append(mid)
            used_faces.add(face)
        return objs, imgs, used_ids, used_faces

    def _update_face_hysteresis(self, hand: _CubeHandState, raw_faces: set[str]) -> set[str]:
        """Lock faces only after consecutive detections; drop after consecutive misses.

        Returns faces that are locked *and* detected this frame (safe for PnP).
        Cold start: if nothing is locked yet, lock all currently visible faces.
        """
        enter_n = self.face_enter_frames
        exit_n = self.face_exit_frames

        if not hand.locked_faces and raw_faces:
            hand.locked_faces = set(raw_faces)
            for face in CUBE_FACE_ORDER:
                hand.face_hit[face] = 0
                hand.face_miss[face] = 0
            return set(raw_faces)

        for face in CUBE_FACE_ORDER:
            if face in raw_faces:
                hand.face_miss[face] = 0
                if face in hand.locked_faces:
                    hand.face_hit[face] = 0
                else:
                    hand.face_hit[face] = int(hand.face_hit.get(face, 0)) + 1
                    if hand.face_hit[face] >= enter_n:
                        hand.locked_faces.add(face)
                        hand.face_hit[face] = 0
            else:
                hand.face_hit[face] = 0
                if face in hand.locked_faces:
                    hand.face_miss[face] = int(hand.face_miss.get(face, 0)) + 1
                    if hand.face_miss[face] >= exit_n:
                        hand.locked_faces.discard(face)
                        hand.face_miss[face] = 0
                else:
                    hand.face_miss[face] = 0

        return hand.locked_faces & raw_faces

    def _optical_flow_correspondences(
        self,
        hand: _CubeHandState,
        gray: np.ndarray,
        camera_matrix: np.ndarray,
        dist_coeffs: np.ndarray,
    ) -> tuple[list[np.ndarray], list[np.ndarray]]:
        if not self.enable_optical_flow or hand.prev_gray is None or hand.prev_t is None:
            return [], []
        mask = self._visible_corner_mask(hand, hand.prev_t)
        idx = np.where(mask)[0]
        if len(idx) < 4:
            return [], []
        obj = hand.obj_xyz[idx]
        rvec = _matrix_to_rodrigues(hand.prev_t[:3, :3])
        tvec = hand.prev_t[:3, 3].reshape(3, 1)
        proj, _ = cv2.projectPoints(obj, rvec, tvec, camera_matrix, dist_coeffs)
        pts0 = proj.reshape(-1, 1, 2).astype(np.float32)
        pts1, status, _ = cv2.calcOpticalFlowPyrLK(hand.prev_gray, gray, pts0, None, **self._lk_params)
        if pts1 is None or status is None:
            return [], []
        status = status.reshape(-1)
        h, w = gray.shape[:2]
        objs: list[np.ndarray] = []
        imgs: list[np.ndarray] = []
        for i, ok in enumerate(status):
            if not ok:
                continue
            p = pts1[i, 0]
            if p[0] < 0 or p[1] < 0 or p[0] >= w or p[1] >= h:
                continue
            # Reject huge jumps (likely bad tracks).
            if float(np.linalg.norm(p - pts0[i, 0])) > 40.0:
                continue
            objs.append(obj[i])
            imgs.append(p.astype(np.float64))
        return objs, imgs

    def _template_correspondences(
        self,
        hand: _CubeHandState,
        gray: np.ndarray,
        camera_matrix: np.ndarray,
        dist_coeffs: np.ndarray,
        already_faces: set[str],
    ) -> tuple[list[np.ndarray], list[np.ndarray]]:
        if not self.enable_template_match or hand.prev_t is None or not hand.templates:
            return [], []
        objs: list[np.ndarray] = []
        imgs: list[np.ndarray] = []
        h_img, w_img = gray.shape[:2]
        rvec = _matrix_to_rodrigues(hand.prev_t[:3, :3])
        tvec = hand.prev_t[:3, 3].reshape(3, 1)

        for face_i, face in enumerate(CUBE_FACE_ORDER):
            if face in already_faces:
                continue
            mid = int(hand.face_ids[face])
            tmpl = hand.templates.get(mid)
            if tmpl is None:
                continue
            # Skip back-facing faces.
            n_cam = hand.prev_t[:3, :3] @ hand.face_normals[face_i]
            if float(n_cam[2]) >= -0.05:
                continue

            face_idx = [j for j, (f, _, _) in enumerate(hand.meta) if f == face]
            face_obj = hand.obj_xyz[face_idx]
            proj, _ = cv2.projectPoints(face_obj, rvec, tvec, camera_matrix, dist_coeffs)
            pts = proj.reshape(4, 2)
            x0, y0 = np.min(pts, axis=0)
            x1, y1 = np.max(pts, axis=0)
            pad = 12.0
            x0 = int(max(0, x0 - pad))
            y0 = int(max(0, y0 - pad))
            x1 = int(min(w_img, x1 + pad))
            y1 = int(min(h_img, y1 + pad))
            if x1 - x0 < tmpl.shape[1] or y1 - y0 < tmpl.shape[0]:
                continue
            roi = gray[y0:y1, x0:x1]
            if roi.size == 0:
                continue
            # Multi-scale template match (scale by projected side length).
            side = float(np.mean([np.linalg.norm(pts[(i + 1) % 4] - pts[i]) for i in range(4)]))
            scale = side / float(tmpl.shape[0])
            scale = float(np.clip(scale, 0.35, 2.5))
            tw = max(16, int(round(tmpl.shape[1] * scale)))
            th = max(16, int(round(tmpl.shape[0] * scale)))
            if tw >= roi.shape[1] or th >= roi.shape[0]:
                continue
            tmpl_r = cv2.resize(tmpl, (tw, th), interpolation=cv2.INTER_AREA)
            res = cv2.matchTemplate(roi, tmpl_r, cv2.TM_CCOEFF_NORMED)
            _, max_val, _, max_loc = cv2.minMaxLoc(res)
            if float(max_val) < self.template_match_threshold:
                continue
            # Map template corners (TL,TR,BR,BL) into full image.
            tl = np.array([max_loc[0] + x0, max_loc[1] + y0], dtype=np.float64)
            tr = tl + np.array([tw, 0.0])
            br = tl + np.array([tw, th])
            bl = tl + np.array([0.0, th])
            img_corners = [tl, tr, br, bl]
            for k, j in enumerate(face_idx):
                objs.append(hand.obj_xyz[j])
                imgs.append(img_corners[k])
        return objs, imgs

    def _predict_pose(self, hand: _CubeHandState) -> np.ndarray | None:
        """Constant-velocity prediction in camera frame for edge / weak init."""
        if hand.prev_t is None:
            return None
        if (
            self.enable_motion_predict
            and hand.motion_delta is not None
            and hand.frames_since_grounding > 0
        ):
            return hand.motion_delta @ hand.prev_t
        return hand.prev_t

    def _edge_correspondences(
        self,
        hand: _CubeHandState,
        gray: np.ndarray,
        camera_matrix: np.ndarray,
        dist_coeffs: np.ndarray,
        init_pose: np.ndarray,
    ) -> tuple[list[np.ndarray], list[np.ndarray]]:
        """Snap projected cube wireframe samples to strong image gradients."""
        if not self.enable_edge_align:
            return [], []
        h_img, w_img = gray.shape[:2]
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        mag = cv2.magnitude(gx, gy)

        r_c = init_pose[:3, :3]
        rvec = _matrix_to_rodrigues(r_c)
        tvec = init_pose[:3, 3].reshape(3, 1)
        verts = self._wire_verts
        n_samp = max(3, int(self.edge_samples_per_edge))
        search = max(2, int(self.edge_search_px))
        grad_min = float(self.edge_grad_min)

        objs: list[np.ndarray] = []
        imgs: list[np.ndarray] = []
        for (i0, i1), (f_a, f_b) in zip(self._wire_edges, self._wire_edge_faces, strict=True):
            # Edge visible if either adjacent face points toward camera.
            n_a = r_c @ self._face_normal_lookup[f_a]
            n_b = r_c @ self._face_normal_lookup[f_b]
            if float(n_a[2]) >= -0.02 and float(n_b[2]) >= -0.02:
                continue
            p0 = verts[i0]
            p1 = verts[i1]
            for s in np.linspace(0.15, 0.85, n_samp):
                p3 = (1.0 - s) * p0 + s * p1
                proj, _ = cv2.projectPoints(
                    p3.reshape(1, 3), rvec, tvec, camera_matrix, dist_coeffs
                )
                # Neighbor sample for image-space edge direction.
                p3b = (1.0 - min(1.0, s + 0.05)) * p0 + min(1.0, s + 0.05) * p1
                proj_b, _ = cv2.projectPoints(
                    p3b.reshape(1, 3), rvec, tvec, camera_matrix, dist_coeffs
                )
                xy = proj.reshape(2)
                xy_b = proj_b.reshape(2)
                if not (0 <= xy[0] < w_img and 0 <= xy[1] < h_img):
                    continue
                tang = xy_b - xy
                tn = float(np.linalg.norm(tang))
                if tn < 1e-3:
                    continue
                tang /= tn
                normal = np.array([-tang[1], tang[0]], dtype=np.float64)
                best_val = -1.0
                best_xy = xy
                for k in range(-search, search + 1):
                    q = xy + k * normal
                    ix, iy = int(round(q[0])), int(round(q[1]))
                    if ix < 1 or iy < 1 or ix >= w_img - 1 or iy >= h_img - 1:
                        continue
                    val = float(mag[iy, ix])
                    if val > best_val:
                        best_val = val
                        best_xy = np.array([ix, iy], dtype=np.float64)
                if best_val < grad_min:
                    continue
                # Reject snaps that move too far (likely wrong edge / hand).
                if float(np.linalg.norm(best_xy - xy)) > search + 0.5:
                    continue
                objs.append(p3.astype(np.float64))
                imgs.append(best_xy)
        return objs, imgs

    def _refine_image_corner(
        self,
        gray: np.ndarray,
        pred_xy: np.ndarray,
    ) -> np.ndarray | None:
        """Shi-Tomasi refine near a predicted marker corner; None if occluded/weak."""
        win = max(7, int(self.partial_corner_win) | 1)  # odd
        half = win // 2
        h, w = gray.shape[:2]
        px, py = float(pred_xy[0]), float(pred_xy[1])
        x0 = int(max(0, round(px) - half))
        y0 = int(max(0, round(py) - half))
        x1 = int(min(w, round(px) + half + 1))
        y1 = int(min(h, round(py) + half + 1))
        if x1 - x0 < 5 or y1 - y0 < 5:
            return None
        roi = gray[y0:y1, x0:x1]
        pts = cv2.goodFeaturesToTrack(
            roi,
            maxCorners=1,
            qualityLevel=0.02,
            minDistance=3,
            blockSize=5,
            useHarrisDetector=False,
        )
        if pts is None or len(pts) == 0:
            return None
        p = pts[0, 0].astype(np.float64) + np.array([x0, y0], dtype=np.float64)
        if float(np.linalg.norm(p - np.array([px, py], dtype=np.float64))) > self.partial_corner_max_dist_px:
            return None
        return p

    def _partial_corner_correspondences(
        self,
        hand: _CubeHandState,
        gray: np.ndarray,
        camera_matrix: np.ndarray,
        dist_coeffs: np.ndarray,
        already_faces: set[str],
    ) -> tuple[list[np.ndarray], list[np.ndarray]]:
        """For undecoded faces: re-detect still-visible corners near projections."""
        if not self.enable_partial_corners or hand.prev_t is None:
            return [], []
        objs: list[np.ndarray] = []
        imgs: list[np.ndarray] = []
        rvec = _matrix_to_rodrigues(hand.prev_t[:3, :3])
        tvec = hand.prev_t[:3, 3].reshape(3, 1)
        h_img, w_img = gray.shape[:2]

        for face_i, face in enumerate(CUBE_FACE_ORDER):
            if face in already_faces:
                continue
            n_cam = hand.prev_t[:3, :3] @ hand.face_normals[face_i]
            if float(n_cam[2]) >= -0.05:
                continue
            face_idx = [j for j, (f, _, _) in enumerate(hand.meta) if f == face]
            face_obj = hand.obj_xyz[face_idx]
            proj, _ = cv2.projectPoints(face_obj, rvec, tvec, camera_matrix, dist_coeffs)
            preds = proj.reshape(4, 2)
            for k, j in enumerate(face_idx):
                pred = preds[k]
                if pred[0] < 0 or pred[1] < 0 or pred[0] >= w_img or pred[1] >= h_img:
                    continue
                refined = self._refine_image_corner(gray, pred)
                if refined is None:
                    continue
                objs.append(hand.obj_xyz[j])
                imgs.append(refined)
        return objs, imgs

    def _estimate_hand(
        self,
        hand: _CubeHandState,
        gray: np.ndarray,
        id_to_corners: dict[int, np.ndarray],
        camera_matrix: np.ndarray,
        dist_coeffs: np.ndarray,
    ) -> DetectedPose | None:
        raw_faces = {
            face for mid, face in hand.id_to_face.items() if mid in id_to_corners
        }
        gated_faces = self._update_face_hysteresis(hand, raw_faces)
        det_obj, det_img, used_ids, used_faces = self._collect_detect_correspondences(
            hand, id_to_corners, only_faces=gated_faces
        )
        flow_obj, flow_img = self._optical_flow_correspondences(hand, gray, camera_matrix, dist_coeffs)
        tmpl_obj, tmpl_img = self._template_correspondences(
            hand, gray, camera_matrix, dist_coeffs, already_faces=used_faces
        )
        part_obj, part_img = self._partial_corner_correspondences(
            hand, gray, camera_matrix, dist_coeffs, already_faces=used_faces
        )

        init_pose = self._predict_pose(hand)
        if init_pose is None:
            init_pose = hand.prev_t
        edge_obj: list[np.ndarray] = []
        edge_img: list[np.ndarray] = []
        if init_pose is not None:
            edge_obj, edge_img = self._edge_correspondences(
                hand, gray, camera_matrix, dist_coeffs, init_pose
            )

        # Grounding: PnP from hysteresis-gated decoded markers; warm-start from memory.
        ground_pose = None
        ground_err = None
        if len(used_faces) >= self.min_detect_faces and len(det_obj) >= 4:
            ground_pose, ground_err = solve_cube_pnp(
                det_obj,
                det_img,
                camera_matrix,
                dist_coeffs,
                max_reproj_err_px=self.cube_max_reproj_err_px,
                init_pose=init_pose,
            )

        # Trusted ArUco: commit decode immediately (One-Euro handles noise vs motion).
        if ground_pose is not None and self.trust_decoded_aruco:
            return self._commit_memory(
                hand,
                ground_pose,
                gray=gray,
                grounded=True,
                n_ground_faces=len(used_faces),
                source="detect",
                err=ground_err,
                used_ids=used_ids,
            )

        # Weak path only when no trusted decode (or trust disabled below).
        weak_pose = None
        weak_err = None
        weak_source = "track"
        weak_extra = bool(flow_obj or tmpl_obj or part_obj or edge_obj)
        if ground_pose is None or len(used_faces) < max(2, self.min_detect_faces):
            objs = list(det_obj)
            imgs = list(det_img)
            objs.extend(flow_obj)
            imgs.extend(flow_img)
            objs.extend(tmpl_obj)
            imgs.extend(tmpl_img)
            objs.extend(part_obj)
            imgs.extend(part_img)
            objs.extend(edge_obj)
            imgs.extend(edge_img)
            if edge_obj and not (flow_obj or tmpl_obj or part_obj or det_obj):
                weak_source = "edge"
            elif det_obj and weak_extra:
                weak_source = "fuse"
            elif not det_obj and weak_extra:
                weak_source = "track"
            else:
                weak_source = "detect"
            if len(objs) >= 4:
                weak_pose, weak_err = solve_cube_pnp(
                    objs,
                    imgs,
                    camera_matrix,
                    dist_coeffs,
                    max_reproj_err_px=self.cube_max_reproj_err_px
                    * (1.0 if ground_pose is not None else 1.35),
                    init_pose=init_pose,
                )

        # Edge-only retry if other weak cues failed but wireframe still snaps.
        if weak_pose is None and len(edge_obj) >= 6 and init_pose is not None:
            weak_pose, weak_err = solve_cube_pnp(
                edge_obj,
                edge_img,
                camera_matrix,
                dist_coeffs,
                max_reproj_err_px=self.track_max_reproj_err_px,
                init_pose=init_pose,
            )
            if weak_pose is not None:
                weak_source = "edge"

        if ground_pose is not None and hand.prev_t is not None and len(used_faces) < 2:
            # Only when trust_decoded_aruco=False: reject wild single-face jumps.
            if (
                _pose_translation_m(hand.prev_t, ground_pose) > 3.0 * self.pose_step_trans_m
                or _pose_rotation_deg(hand.prev_t, ground_pose) > 3.0 * self.pose_step_rot_deg
            ):
                ground_pose = None

        if ground_pose is not None:
            return self._commit_memory(
                hand,
                ground_pose,
                gray=gray,
                grounded=True,
                n_ground_faces=len(used_faces),
                source="detect",
                err=ground_err,
                used_ids=used_ids,
            )

        # Prefer hold over committing a drifting / mismatched weak estimate.
        if weak_pose is not None and hand.prev_t is not None:
            jump_t = _pose_translation_m(hand.prev_t, weak_pose)
            jump_r = _pose_rotation_deg(hand.prev_t, weak_pose)
            err_bad = weak_err is not None and float(weak_err) > self.track_max_reproj_err_px
            jump_bad = jump_t > self.track_max_jump_trans_m or jump_r > self.track_max_jump_rot_deg
            if err_bad or jump_bad:
                weak_pose = None

        if weak_pose is not None:
            return self._commit_memory(
                hand,
                weak_pose,
                gray=gray,
                grounded=False,
                n_ground_faces=0,
                source=weak_source,
                err=weak_err,
                used_ids=used_ids,
            )

        can_hold = hand.prev_t is not None and (
            self.hold_forever or hand.age < self.max_hold_frames
        )
        if can_hold:
            hand.age += 1
            hand.frames_since_grounding = min(hand.frames_since_grounding + 1, 10**9)
            hand.prev_gray = gray.copy()
            return DetectedPose(
                t_cam=hand.prev_t.copy(),
                marker_ids=[],
                reproj_err_px=None,
                source="hold",
                frames_since_grounding=hand.frames_since_grounding,
                jitter_trans_raw_mm=hand.jitter_trans_raw.push(0.0),
                jitter_trans_filt_mm=hand.jitter_trans_filt.push(0.0),
                jitter_rot_raw_deg=hand.jitter_rot_raw.push(0.0),
                jitter_rot_filt_deg=hand.jitter_rot_filt.push(0.0),
                n_ground_faces=0,
            )

        hand.prev_t = None
        hand.motion_delta = None
        hand.prev_gray = gray.copy()
        hand.age = 0
        hand.frames_since_grounding = 10**9
        return None

    def detect(
        self,
        frame_bgr: np.ndarray,
        camera_matrix: np.ndarray,
        dist_coeffs: np.ndarray,
    ) -> TrackerFrame:
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        if self._detector is not None:
            corners, ids, _ = self._detector.detectMarkers(gray)
        else:
            corners, ids, _ = cv2.aruco.detectMarkers(gray, self.dictionary, parameters=self.detector_params)

        if self.refine_corners_subpix and corners is not None and len(corners) > 0:
            corners = refine_aruco_corners_subpix(
                gray,
                corners,
                win=self.corner_subpix_win,
                max_iter=self.corner_subpix_max_iter,
                epsilon=self.corner_subpix_eps,
            )

        out = TrackerFrame(corners=corners, ids=ids)
        live_origin: DetectedPose | None = None
        origin_quality_ok = False
        id_to_corners: dict[int, np.ndarray] = {}

        if ids is not None and len(ids) > 0:
            ids_flat = ids.reshape(-1)
            for corner, mid in zip(corners, ids_flat, strict=True):
                mid_i = int(mid)
                id_to_corners[mid_i] = np.asarray(corner, dtype=np.float64).reshape(4, 2)
                if mid_i != self.origin_id:
                    continue
                length = self.origin_length_m
                pose, reproj = estimate_marker_pose(corner, length, camera_matrix, dist_coeffs)
                if pose is None or reproj is None:
                    continue
                side_px = _mean_side_px(corner)
                live_origin = DetectedPose(
                    t_cam=pose,
                    marker_ids=[self.origin_id],
                    reproj_err_px=reproj,
                    side_px=side_px,
                    source="detect",
                )
                origin_quality_ok = self._origin_quality_ok(side_px, reproj)

        out.left = self._estimate_hand(self._left, gray, id_to_corners, camera_matrix, dist_coeffs)
        out.right = self._estimate_hand(self._right, gray, id_to_corners, camera_matrix, dist_coeffs)
        out.left_source = out.left.source if out.left is not None else "none"
        out.right_source = out.right.source if out.right is not None else "none"

        out.origin, out.origin_source = self._resolve_origin(live_origin, quality_ok=origin_quality_ok)
        self._fill_table_poses(out)
        return out

    def draw_axes(
        self,
        frame_bgr: np.ndarray,
        tracked: TrackerFrame,
        camera_matrix: np.ndarray,
        dist_coeffs: np.ndarray,
        axis_length_m: float = 0.04,
    ) -> np.ndarray:
        vis = frame_bgr.copy()
        if tracked.corners is not None and tracked.ids is not None:
            cv2.aruco.drawDetectedMarkers(vis, tracked.corners, tracked.ids)

        entries: list[tuple[DetectedPose, str, tuple[int, int, int]]] = []
        if tracked.origin is not None:
            color = (0, 255, 255) if tracked.origin_source == "live" else (0, 165, 255)
            entries.append((tracked.origin, f"origin/{tracked.origin_source}", color))
        if tracked.left is not None:
            entries.append(
                (tracked.left, f"left/{tracked.left_source} {tracked.left.marker_ids}", (0, 255, 0))
            )
        if tracked.right is not None:
            entries.append(
                (tracked.right, f"right/{tracked.right_source} {tracked.right.marker_ids}", (255, 128, 0))
            )

        for pose, label, color in entries:
            rvec = _matrix_to_rodrigues(pose.t_cam[:3, :3])
            tvec = pose.t_cam[:3, 3].reshape(3, 1)
            cv2.drawFrameAxes(vis, camera_matrix, dist_coeffs, rvec, tvec, axis_length_m)
            img_pts, _ = cv2.projectPoints(
                np.zeros((1, 3), dtype=np.float64),
                rvec,
                tvec,
                camera_matrix,
                dist_coeffs,
            )
            x, y = int(img_pts[0, 0, 0]), int(img_pts[0, 0, 1])
            cv2.putText(
                vis,
                label,
                (x + 8, max(20, y - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                2,
                cv2.LINE_AA,
            )
        return vis
