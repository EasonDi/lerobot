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

"""Visual test UI for ``bi_aruco_cubes`` teleoperator.

Camera view + right-hand status panel (origin, left/right cards, jitter, keys).

Examples:
  python examples/aruco_cubes/viz_bi_aruco_cubes.py
  python examples/aruco_cubes/viz_bi_aruco_cubes.py --serial=CP0T263000CW
  python examples/aruco_cubes/viz_bi_aruco_cubes.py --camera_type=opencv --opencv_index=0
  python examples/aruco_cubes/viz_bi_aruco_cubes.py \\
      --left_calib=examples/aruco_cubes/calib/left_yaws.json \\
      --right_calib=examples/aruco_cubes/calib/right_yaws.json
"""

from __future__ import annotations

import argparse
import time

import cv2

from lerobot.cameras.configs import ColorMode
from lerobot.cameras.opencv.configuration_opencv import OpenCVCameraConfig
from lerobot.cameras.orbbec.configuration_orbbec import OrbbecCameraConfig
from lerobot.teleoperators.bi_aruco_cubes import BiArucoCubes, BiArucoCubesConfig
from lerobot.teleoperators.bi_aruco_cubes.viz_ui import render_teleop_ui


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
        clutch_engage_deg=args.clutch_engage_deg,
        clutch_disengage_deg=args.clutch_disengage_deg,
        fx=args.fx,
        fy=args.fy,
        cx=args.cx,
        cy=args.cy,
        left_calibration_path=args.left_calib or None,
        right_calibration_path=args.right_calib or None,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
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
    parser.add_argument("--clutch_engage_deg", type=float, default=15.0)
    parser.add_argument("--clutch_disengage_deg", type=float, default=25.0)
    parser.add_argument("--fx", type=float, default=None)
    parser.add_argument("--fy", type=float, default=None)
    parser.add_argument("--cx", type=float, default=None)
    parser.add_argument("--cy", type=float, default=None)
    parser.add_argument("--left_calib", default="", help="Path to left cube yaw calibration JSON")
    parser.add_argument("--right_calib", default="", help="Path to right cube yaw calibration JSON")
    parser.add_argument("--panel_width", type=int, default=360, help="Right status panel width (px)")
    parser.add_argument("--id", default="bi_aruco_viz")
    parser.add_argument("--window", default="bi_aruco_cubes")
    args = parser.parse_args()

    cfg = build_config(args)
    teleop = BiArucoCubes(cfg)
    teleop.connect()
    print(f"Connected: {teleop} via {teleop.camera}")
    print("Press q in the window to quit; o clears origin lock.")

    try:
        while True:
            t0 = time.perf_counter()
            action = teleop.get_action()
            vis, tracked, _ = teleop.get_viz_frame()
            if vis is None:
                continue

            dt_ms = (time.perf_counter() - t0) * 1e3
            ui = render_teleop_ui(
                vis_bgr=vis,
                tracked=tracked,
                action=action,
                dt_ms=dt_ms,
                panel_w=args.panel_width,
                footer_lines=("q quit    o clear origin", "clutch: flat ON / tip OFF"),
            )
            cv2.imshow(args.window, ui)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("o"):
                teleop.clear_held_origin()
                print("Cleared held origin; show ID0 clearly to re-lock.")
    finally:
        teleop.disconnect()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
