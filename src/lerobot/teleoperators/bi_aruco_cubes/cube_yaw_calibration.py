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

"""Per-face in-plane yaw calibration for ArUco cubes (discrete 0/90/180/270°)."""

from __future__ import annotations

import itertools
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .aruco_cube_tracker import (
    CUBE_FACE_ORDER,
    build_cube_corner_model,
    solve_cube_pnp,
)

DISCRETE_YAWS_DEG: tuple[float, ...] = (0.0, 90.0, 180.0, 270.0)


@dataclass
class YawCalibrationResult:
    hand: str
    face_ids: dict[str, int]
    face_yaws_deg: dict[str, float]
    cube_length_m: float
    cube_half_size_m: float
    mean_reproj_err_px: float
    num_frames_used: int
    faces_seen: list[str]

    def to_dict(self) -> dict:
        return {
            "hand": self.hand,
            "face_ids": {k: int(v) for k, v in self.face_ids.items()},
            "face_yaws_deg": {k: float(v) for k, v in self.face_yaws_deg.items()},
            "cube_length_m": float(self.cube_length_m),
            "cube_half_size_m": float(self.cube_half_size_m),
            "mean_reproj_err_px": float(self.mean_reproj_err_px),
            "num_frames_used": int(self.num_frames_used),
            "faces_seen": list(self.faces_seen),
        }


def save_yaw_calibration(path: str | Path, result: YawCalibrationResult) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result.to_dict(), indent=2) + "\n", encoding="utf-8")


def load_yaw_calibration(path: str | Path) -> dict[str, float]:
    """Return ``face_yaws_deg`` from a calibration JSON file."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if "face_yaws_deg" not in data:
        raise ValueError(f"Missing face_yaws_deg in {path}")
    return {str(k): float(v) for k, v in data["face_yaws_deg"].items()}


def _collect_correspondences(
    face_ids: dict[str, int],
    id_to_corners: dict[int, np.ndarray],
    obj_xyz: np.ndarray,
    meta: list[tuple[str, int, int]],
) -> tuple[list[np.ndarray], list[np.ndarray], set[str]]:
    id_to_face = {int(v): k for k, v in face_ids.items()}
    objs: list[np.ndarray] = []
    imgs: list[np.ndarray] = []
    used_faces: set[str] = set()
    for mid, corners in id_to_corners.items():
        face = id_to_face.get(int(mid))
        if face is None:
            continue
        pts = np.asarray(corners, dtype=np.float64).reshape(4, 2)
        for j, (f, m, k) in enumerate(meta):
            if m == int(mid) and f == face:
                objs.append(obj_xyz[j])
                imgs.append(pts[k])
        used_faces.add(face)
    return objs, imgs, used_faces


def score_face_yaws(
    face_ids: dict[str, int],
    face_yaws_deg: dict[str, float],
    observations: list[dict[int, np.ndarray]],
    camera_matrix: np.ndarray,
    dist_coeffs: np.ndarray,
    *,
    cube_length_m: float,
    half_size_m: float,
    min_faces: int = 2,
) -> tuple[float, int]:
    """Mean reprojection error over multi-face frames. Returns ``(err, n_frames)``."""
    obj_xyz, _, meta = build_cube_corner_model(
        face_ids,
        cube_length_m=cube_length_m,
        half_size_m=half_size_m,
        face_yaws_deg=face_yaws_deg,
    )
    total = 0.0
    n = 0
    for id_to_corners in observations:
        objs, imgs, used = _collect_correspondences(face_ids, id_to_corners, obj_xyz, meta)
        if len(used) < min_faces or len(objs) < 8:
            continue
        pose, err = solve_cube_pnp(
            objs,
            imgs,
            camera_matrix,
            dist_coeffs,
            max_reproj_err_px=None,
        )
        if pose is None or err is None:
            continue
        total += float(err)
        n += 1
    if n == 0:
        return float("inf"), 0
    return total / n, n


def calibrate_face_yaws_discrete(
    face_ids: dict[str, int],
    observations: list[dict[int, np.ndarray]],
    camera_matrix: np.ndarray,
    dist_coeffs: np.ndarray,
    *,
    hand: str,
    cube_length_m: float,
    half_size_m: float,
    yaw_candidates_deg: tuple[float, ...] = DISCRETE_YAWS_DEG,
    min_faces: int = 2,
) -> YawCalibrationResult:
    """Exhaustive search over discrete per-face yaws (typically 4^6 = 4096)."""
    faces_seen: set[str] = set()
    id_to_face = {int(v): k for k, v in face_ids.items()}
    for obs in observations:
        for mid in obs:
            face = id_to_face.get(int(mid))
            if face is not None:
                faces_seen.add(face)

    search_faces = [f for f in CUBE_FACE_ORDER if f in faces_seen]
    fixed = {f: 0.0 for f in CUBE_FACE_ORDER if f not in faces_seen}

    if len(search_faces) < min_faces:
        raise ValueError(
            f"Need at least {min_faces} distinct faces in observations; "
            f"seen={sorted(faces_seen)}"
        )

    best_err = float("inf")
    best_n = 0
    best_yaws = {**fixed, **{f: 0.0 for f in search_faces}}

    for combo in itertools.product(yaw_candidates_deg, repeat=len(search_faces)):
        yaws = dict(fixed)
        for face, yaw in zip(search_faces, combo, strict=True):
            yaws[face] = float(yaw)
        err, n = score_face_yaws(
            face_ids,
            yaws,
            observations,
            camera_matrix,
            dist_coeffs,
            cube_length_m=cube_length_m,
            half_size_m=half_size_m,
            min_faces=min_faces,
        )
        if n == 0:
            continue
        if err < best_err:
            best_err = err
            best_n = n
            best_yaws = yaws

    if not np.isfinite(best_err) or best_n == 0:
        raise RuntimeError(
            "Calibration failed: no multi-face frames scored successfully. "
            "Collect more samples with ≥2 faces visible."
        )

    return YawCalibrationResult(
        hand=hand,
        face_ids={k: int(v) for k, v in face_ids.items()},
        face_yaws_deg={f: float(best_yaws.get(f, 0.0)) for f in CUBE_FACE_ORDER},
        cube_length_m=float(cube_length_m),
        cube_half_size_m=float(half_size_m),
        mean_reproj_err_px=float(best_err),
        num_frames_used=int(best_n),
        faces_seen=sorted(faces_seen),
    )
