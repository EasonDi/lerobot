#!/usr/bin/env python

# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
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

"""Calibrate per-face sticker yaw for one ArUco cube (discrete 0/90/180/270°).

Paste markers on the correct faces (ID→face fixed) with arbitrary in-plane
rotation. Show the cube to the camera with ≥2 faces visible, sample frames,
then solve for face yaws and write a JSON used by ``bi_aruco_cubes``.

Keys:
  s  sample current frame (needs ≥2 faces of the selected hand)
  c  run discrete search; on success, enable track-test (flow/template/partial)
  t  toggle track-test on/off (after a successful calibrate)
  w  write JSON (--out)
  q  quit

Examples:
  PYTHONPATH=src python examples/aruco_cubes/calibrate_cube_yaw.py \\
      --hand left --out examples/aruco_cubes/calib/left_yaws.json

  PYTHONPATH=src python examples/aruco_cubes/calibrate_cube_yaw.py \\
      --hand right --out examples/aruco_cubes/calib/right_yaws.json --serial=YOUR_SERIAL
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from lerobot.cameras.configs import ColorMode
from lerobot.cameras.opencv.configuration_opencv import OpenCVCameraConfig
from lerobot.cameras.orbbec.configuration_orbbec import OrbbecCameraConfig
from lerobot.teleoperators.bi_aruco_cubes import BiArucoCubes, BiArucoCubesConfig
from lerobot.teleoperators.bi_aruco_cubes.cube_yaw_calibration import (
    YawCalibrationResult,
    calibrate_face_yaws_discrete,
    save_yaw_calibration,
)


def build_config(args: argparse.Namespace) -> BiArucoCubesConfig:
    if args.camera_type == "orbbec":
        camera = OrbbecCameraConfig(
            serial_number=args.serial or "",
            fps=args.fps,
            width=args.width,
            height=args.height,
            color_mode=ColorMode.RGB,
        )
    elif args.camera_type == "opencv":
        camera = OpenCVCameraConfig(
            index_or_path=args.opencv_index,
            fps=args.fps,
            width=args.width,
            height=args.height,
            color_mode=ColorMode.RGB,
        )
    else:
        raise ValueError(f"Unsupported camera_type={args.camera_type!r}")

    return BiArucoCubesConfig(
        id=args.id,
        camera=camera,
        origin_length_m=args.origin_mm / 1000.0,
        cube_length_m=args.cube_mm / 1000.0,
        cube_half_size_m=args.cube_body_mm / 2000.0,
        fx=args.fx,
        fy=args.fy,
        cx=args.cx,
        cy=args.cy,
        # Calibration uses raw marker corners; disable track/hold noise.
        enable_optical_flow=False,
        enable_template_match=False,
        enable_partial_corners=False,
        enable_edge_align=False,
        enable_motion_predict=False,
        hold_origin=False,
        hold_forever=False,
        max_hold_frames=0,
    )


def _set_track_test(teleop: BiArucoCubes, enabled: bool) -> None:
    """Enable/disable weak tracking for post-calib visual testing."""
    tr = teleop.tracker
    tr.enable_optical_flow = enabled
    tr.enable_template_match = enabled
    tr.enable_partial_corners = enabled
    tr.enable_edge_align = enabled
    tr.enable_motion_predict = enabled
    tr.hold_forever = enabled
    tr.hold_origin = enabled
    tr.max_hold_frames = 90 if enabled else 0
    if not enabled:
        teleop.tracker.reset_cube_tracks()


def _hand_pose_source(tracked, hand: str) -> str:
    pose = tracked.left if hand == "left" else tracked.right
    if pose is None:
        return "none"
    return str(pose.source)


def _hand_face_ids(teleop: BiArucoCubes, hand: str) -> dict[str, int]:
    if hand == "left":
        return dict(teleop.tracker.left_face_ids)
    if hand == "right":
        return dict(teleop.tracker.right_face_ids)
    raise ValueError(hand)


def _filter_hand_corners(
    corners: np.ndarray | None,
    ids: np.ndarray | None,
    face_ids: dict[str, int],
) -> tuple[dict[int, np.ndarray], list[str]]:
    wanted = {int(v): k for k, v in face_ids.items()}
    out: dict[int, np.ndarray] = {}
    faces: list[str] = []
    if corners is None or ids is None or len(ids) == 0:
        return out, faces
    for corner, mid in zip(corners, ids.reshape(-1), strict=True):
        mid_i = int(mid)
        if mid_i not in wanted:
            continue
        out[mid_i] = np.asarray(corner, dtype=np.float64).reshape(4, 2)
        faces.append(wanted[mid_i])
    return out, sorted(set(faces))


def _hud(lines: list[str], frame: np.ndarray) -> np.ndarray:
    out = frame.copy()
    for i, line in enumerate(lines):
        y = 24 + i * 22
        cv2.putText(out, line, (11, y + 1), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(out, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (240, 240, 240), 1, cv2.LINE_AA)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--hand", choices=("left", "right"), required=True)
    parser.add_argument("--out", type=Path, required=True, help="Output JSON path")
    parser.add_argument("--camera_type", choices=("orbbec", "opencv"), default="orbbec")
    parser.add_argument("--serial", default="", help="Orbbec serial_number (empty = first device)")
    parser.add_argument("--opencv_index", type=int, default=0)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--origin_mm", type=float, default=60.0)
    parser.add_argument("--cube_mm", type=float, default=60.0, help="ArUco black-square edge length (mm)")
    parser.add_argument(
        "--cube_body_mm",
        type=float,
        default=80.0,
        help="Physical cube edge length (mm); half-size = this/2",
    )
    parser.add_argument("--fx", type=float, default=None)
    parser.add_argument("--fy", type=float, default=None)
    parser.add_argument("--cx", type=float, default=None)
    parser.add_argument("--cy", type=float, default=None)
    parser.add_argument("--id", default="bi_aruco_calib")
    parser.add_argument("--window", default="calibrate_cube_yaw")
    parser.add_argument("--min_faces", type=int, default=2)
    args = parser.parse_args()

    cfg = build_config(args)
    teleop = BiArucoCubes(cfg)
    teleop.connect()
    face_ids = _hand_face_ids(teleop, args.hand)
    half = teleop.tracker.cube_half_size_m
    length = teleop.tracker.cube_length_m

    observations: list[dict[int, np.ndarray]] = []
    result: YawCalibrationResult | None = None
    faces_seen_total: set[str] = set()
    track_test = False

    print(f"Calibrating {args.hand} cube. Face IDs: {face_ids}")
    print("Keys: s=sample  c=calibrate(+track test)  t=toggle track  w=write  q=quit")
    print(f"Will write to: {args.out}")

    try:
        while True:
            teleop.get_action()
            vis, tracked, _ = teleop.get_viz_frame()
            if vis is None or tracked is None:
                continue

            id_to_corners, faces_now = _filter_hand_corners(tracked.corners, tracked.ids, face_ids)
            ok_sample = len(faces_now) >= args.min_faces
            src = _hand_pose_source(tracked, args.hand)

            lines = [
                f"yaw calib [{args.hand}]  s/c/t/w/q   track_test={'ON' if track_test else 'OFF'}",
                f"now faces={faces_now if faces_now else '[]'}  "
                f"({'OK to sample' if ok_sample else f'need >={args.min_faces} faces'})  "
                f"pose={src}",
                f"samples={len(observations)}  faces_seen={sorted(faces_seen_total) or '[]'}",
            ]
            if result is not None:
                lines.append(
                    f"last: err={result.mean_reproj_err_px:.2f}px  "
                    f"frames={result.num_frames_used}  yaws={result.face_yaws_deg}"
                )
            else:
                lines.append("last: (not calibrated yet)")
            vis = _hud(lines, vis)

            cv2.imshow(args.window, vis)
            key = cv2.waitKey(1) & 0xFF

            if key in (ord("q"), 27):
                break

            if key == ord("s"):
                if not ok_sample:
                    print(f"Skip sample: need ≥{args.min_faces} faces, got {faces_now}")
                    continue
                observations.append({mid: pts.copy() for mid, pts in id_to_corners.items()})
                faces_seen_total.update(faces_now)
                print(f"Sampled #{len(observations)} faces={faces_now} total_seen={sorted(faces_seen_total)}")

            if key == ord("c"):
                if len(observations) < 3:
                    print("Need at least ~3 multi-face samples (press s while rotating the cube).")
                    continue
                if teleop._camera_matrix is None:
                    print("Camera matrix not ready yet.")
                    continue
                print(f"Searching discrete yaws over {len(observations)} samples …")
                try:
                    result = calibrate_face_yaws_discrete(
                        face_ids,
                        observations,
                        teleop._camera_matrix,
                        teleop._dist_coeffs,
                        hand=args.hand,
                        cube_length_m=length,
                        half_size_m=half,
                        min_faces=args.min_faces,
                    )
                except (ValueError, RuntimeError) as exc:
                    print(f"Calibration failed: {exc}")
                    result = None
                    continue
                teleop.tracker.set_face_yaws(args.hand, result.face_yaws_deg)
                print(
                    f"OK  mean_reproj={result.mean_reproj_err_px:.2f}px  "
                    f"frames={result.num_frames_used}  yaws={result.face_yaws_deg}"
                )
                if result.mean_reproj_err_px > 3.0:
                    print("Warning: error > 3px — collect more multi-face views / check face IDs.")
                track_test = True
                _set_track_test(teleop, True)
                print("Track test ON: flow + template + partial + edge + hold (press t to toggle)")

            if key == ord("t"):
                if result is None:
                    print("Track test needs a successful calibrate first (press c).")
                    continue
                track_test = not track_test
                _set_track_test(teleop, track_test)
                print(f"Track test {'ON' if track_test else 'OFF'}")

            if key == ord("w"):
                if result is None:
                    print("Nothing to write — press c after sampling.")
                    continue
                save_yaw_calibration(args.out, result)
                print(f"Wrote {args.out}")
    finally:
        teleop.disconnect()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
