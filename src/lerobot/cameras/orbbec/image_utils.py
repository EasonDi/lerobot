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

"""Convert Orbbec SDK color frames to RGB numpy arrays."""

from __future__ import annotations

from typing import Any

import cv2  # type: ignore
import numpy as np
from numpy.typing import NDArray

try:
    from pyorbbecsdk import OBFormat, VideoFrame

    _PYORBBECSDK_AVAILABLE = True
except ImportError:  # pragma: no cover
    OBFormat = None  # type: ignore[assignment,misc]
    VideoFrame = Any  # type: ignore[assignment,misc]
    _PYORBBECSDK_AVAILABLE = False


def _yuyv_to_rgb(data: NDArray[Any], width: int, height: int) -> NDArray[Any]:
    yuyv = data.reshape((height, width, 2))
    bgr = cv2.cvtColor(yuyv, cv2.COLOR_YUV2BGR_YUYV)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _uyvy_to_rgb(data: NDArray[Any], width: int, height: int) -> NDArray[Any]:
    uyvy = data.reshape((height, width, 2))
    bgr = cv2.cvtColor(uyvy, cv2.COLOR_YUV2BGR_UYVY)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def color_frame_to_rgb(frame: VideoFrame) -> NDArray[Any]:
    """Convert an Orbbec color ``VideoFrame`` to an ``(H, W, 3)`` RGB uint8 array."""
    if not _PYORBBECSDK_AVAILABLE:
        raise ImportError("pyorbbecsdk is required for Orbbec cameras.")

    width = frame.get_width()
    height = frame.get_height()
    color_format = frame.get_format()
    data = np.asanyarray(frame.get_data())

    if color_format == OBFormat.RGB:
        rgb = np.resize(data, (height, width, 3)).copy()
        return rgb.astype(np.uint8, copy=False)

    if color_format == OBFormat.BGR:
        bgr = np.resize(data, (height, width, 3))
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    if color_format == OBFormat.YUYV:
        return _yuyv_to_rgb(np.resize(data, (height, width, 2)), width, height)

    if color_format == OBFormat.UYVY:
        return _uyvy_to_rgb(np.resize(data, (height, width, 2)), width, height)

    if color_format == OBFormat.MJPG:
        bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if bgr is None:
            raise RuntimeError("Failed to decode MJPG color frame.")
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    raise RuntimeError(f"Unsupported Orbbec color format: {color_format}")


def opencv_intrinsics_from_orbbec(
    intrinsic: Any,
    distortion: Any | None = None,
    *,
    stream_width: int | None = None,
    stream_height: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert Orbbec ``OBCameraIntrinsic`` (+ optional distortion) to OpenCV ``K`` / ``dist``.

    Returns:
        camera_matrix (3x3 float64), dist_coeffs (Nx1 float64, OpenCV order k1,k2,p1,p2,k3[,k4,k5,k6]).
    """
    fx = float(intrinsic.fx)
    fy = float(intrinsic.fy)
    cx = float(intrinsic.cx)
    cy = float(intrinsic.cy)
    cal_w = int(getattr(intrinsic, "width", 0) or 0)
    cal_h = int(getattr(intrinsic, "height", 0) or 0)

    if stream_width and cal_w > 0 and stream_width != cal_w:
        sx = float(stream_width) / float(cal_w)
        fx *= sx
        cx *= sx
    if stream_height and cal_h > 0 and stream_height != cal_h:
        sy = float(stream_height) / float(cal_h)
        fy *= sy
        cy *= sy

    camera_matrix = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)

    if distortion is None:
        dist_coeffs = np.zeros((5, 1), dtype=np.float64)
    else:
        dist_coeffs = np.array(
            [
                float(distortion.k1),
                float(distortion.k2),
                float(distortion.p1),
                float(distortion.p2),
                float(distortion.k3),
                float(getattr(distortion, "k4", 0.0)),
                float(getattr(distortion, "k5", 0.0)),
                float(getattr(distortion, "k6", 0.0)),
            ],
            dtype=np.float64,
        ).reshape(-1, 1)
        # Drop trailing zeros beyond k3 when unused (OpenCV accepts 4/5/8/12/14).
        if abs(dist_coeffs[5, 0]) < 1e-12 and abs(dist_coeffs[6, 0]) < 1e-12 and abs(dist_coeffs[7, 0]) < 1e-12:
            dist_coeffs = dist_coeffs[:5]

    return camera_matrix, dist_coeffs


def apply_cv2_rotation_to_intrinsics(
    camera_matrix: np.ndarray,
    width: int,
    height: int,
    rotation: int | None,
) -> tuple[np.ndarray, int, int]:
    """Adjust ``K`` when frames are rotated with ``cv2.rotate``.

    Note: ``cv2.ROTATE_90_CLOCKWISE`` is ``0`` in OpenCV, so ``None`` means no
    rotation — do not treat ``0`` as identity.
    """
    k = np.asarray(camera_matrix, dtype=np.float64).copy()
    fx, fy, cx, cy = float(k[0, 0]), float(k[1, 1]), float(k[0, 2]), float(k[1, 2])
    w, h = int(width), int(height)

    if rotation is None:
        return k, w, h
    if rotation == cv2.ROTATE_90_CLOCKWISE:
        k[0, 0], k[1, 1] = fy, fx
        k[0, 2], k[1, 2] = float(h - 1) - cy, cx
        return k, h, w
    if rotation == cv2.ROTATE_90_COUNTERCLOCKWISE:
        k[0, 0], k[1, 1] = fy, fx
        k[0, 2], k[1, 2] = cy, float(w - 1) - cx
        return k, h, w
    if rotation == cv2.ROTATE_180:
        k[0, 2] = float(w - 1) - cx
        k[1, 2] = float(h - 1) - cy
        return k, w, h
    return k, w, h
