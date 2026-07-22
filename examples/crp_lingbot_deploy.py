#!/usr/bin/env python3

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

"""
Deploy LingBot-VLA on a CRP arm via the official WebSocket inference server.

LingBot is **not** a built-in LeRobot policy. Run inference separately:

    conda activate lingbotvla_deploy
    export QWEN25_PATH=~/models/Qwen2.5-VL-3B-Instruct
    cd ~/lingbot-vla
    python -m deploy.lingbot_vla_policy \\
        --model_path ~/models/crp_insert_blue_tube_ckpt \\
        --norm_path assets/norm_stats/crp_arm.json \\
        --port 8006 --use_length 25

Then run this client (robot I/O only):

    conda activate lerobot
    cd ~/lerobot
    uv run python examples/crp_lingbot_deploy.py \\
        --lingbot_root ~/lingbot-vla \\
        --host 127.0.0.1 --port 8006 \\
        --robot_port 192.168.0.100 \\
        --task "insert the blue tube" \\
        --top_camera 0 --wrist_camera 2

``--host`` / ``--port`` talk to the LingBot WebSocket server. ``--robot_port`` is the CRP
controller IP (Ethernet; passed to ``CrpRobotPy.connect``, default ``192.168.0.100``),
not a USB serial device.

Observation keys must match ``configs/robot_configs/crp_arm.yaml`` on the LingBot side
(``observation.images.top`` / ``wrist``, 6-D ``observation.state``, 7-D action placeholder).
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import numpy as np

from lerobot.cameras.opencv.configuration_opencv import OpenCVCameraConfig
from lerobot.robots import make_robot_from_config
from lerobot.robots.crp_arm.config_crp_arm import CRPArmConfig

logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="CRP arm client for LingBot-VLA WebSocket policy server.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--lingbot_root",
        type=Path,
        default=Path.home() / "lingbot-vla",
        help="Path to the lingbot-vla repo (for deploy.websocket_client_policy).",
    )
    parser.add_argument("--host", type=str, default="127.0.0.1", help="WebSocket server host.")
    parser.add_argument("--port", type=int, default=8006, help="WebSocket server port.")
    parser.add_argument(
        "--robot_port",
        type=str,
        default="192.168.0.100",
        help="CRP controller IP (Ethernet; CrpRobotPy.connect).",
    )
    parser.add_argument(
        "--task",
        type=str,
        required=True,
        help="Task string; must match training dataset tasks exactly.",
    )
    parser.add_argument("--robo_name", type=str, default="crp_arm", help="LingBot robot config name for reset().")
    parser.add_argument("--fps", type=int, default=30, help="Control loop frequency.")
    parser.add_argument("--episodes", type=int, default=1, help="Number of episodes to run.")
    parser.add_argument(
        "--max_chunks",
        type=int,
        default=0,
        help="Max policy chunks per episode (0 = until Ctrl+C or interactive quit).",
    )
    parser.add_argument(
        "--chunk_size",
        type=int,
        default=50,
        help="Action horizon placeholder sent to the server (training chunk_size).",
    )
    parser.add_argument("--top_camera", type=int, default=0, help="OpenCV index for top camera.")
    parser.add_argument("--wrist_camera", type=int, default=2, help="OpenCV index for wrist camera.")
    parser.add_argument(
        "--speed_ratio",
        type=int,
        default=20,
        help="CRP speed ratio applied on connect (lower is safer for first runs).",
    )
    parser.add_argument(
        "--interactive",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Prompt between chunks (recommended for first real-robot trials).",
    )
    parser.add_argument(
        "--skip_confirm",
        action="store_true",
        help="Skip the pre-run safety confirmation prompt.",
    )
    return parser.parse_args()


def import_lingbot_client(lingbot_root: Path):
    deploy_dir = lingbot_root / "deploy"
    if not deploy_dir.is_dir():
        raise FileNotFoundError(
            f"LingBot deploy package not found at {deploy_dir}. "
            "Clone lingbot-vla and pass --lingbot_root correctly."
        )
    root_str = str(lingbot_root.resolve())
    if root_str not in sys.path:
        sys.path.insert(0, root_str)
    from deploy.websocket_client_policy import WebsocketClientPolicy

    return WebsocketClientPolicy


def to_hwc_uint8(img: np.ndarray) -> np.ndarray:
    """Ensure HWC uint8 RGB for LingBot image preprocessing."""
    if img.ndim == 3 and img.shape[0] == 3 and img.shape[-1] != 3:
        img = np.transpose(img, (1, 2, 0))
    if img.dtype != np.uint8:
        if img.max() <= 1.0:
            img = (np.clip(img, 0.0, 1.0) * 255.0).astype(np.uint8)
        else:
            img = img.astype(np.uint8)
    return np.ascontiguousarray(img)


def build_server_observation(raw: dict[str, np.ndarray], task: str, chunk_size: int) -> dict:
    """Build observation dict expected by LingBot FeatureTransform (LeRobot v3 key names)."""
    state = np.array([float(raw[f"j{i}.pos"]) for i in range(1, 7)], dtype=np.float32)
    return {
        "observation.images.top": to_hwc_uint8(raw["top"]),
        "observation.images.wrist": to_hwc_uint8(raw["wrist"]),
        "observation.state": state,
        "action": np.zeros((chunk_size, 7), dtype=np.float32),
        "action_is_pad": np.zeros(chunk_size, dtype=bool),
        "task": task,
    }


def extract_action_chunk(response: dict) -> np.ndarray:
    """Parse WebSocket response into (T, 7) joint+gripper actions."""
    if "action" in response:
        chunk = np.asarray(response["action"], dtype=np.float32)
        if chunk.ndim == 1:
            chunk = chunk[None, :]
        return chunk

    arm_key = "action.arm.position"
    grip_key = "action.effector.position"
    if arm_key in response:
        arm = np.asarray(response[arm_key], dtype=np.float32)
        if arm.ndim == 1:
            arm = arm[None, :]
        if grip_key in response:
            grip = np.asarray(response[grip_key], dtype=np.float32)
            if grip.ndim == 1:
                grip = grip[:, None]
            if grip.shape[0] != arm.shape[0]:
                raise ValueError(f"Mismatched chunk lengths: {arm.shape} vs {grip.shape}")
            return np.concatenate([arm, grip], axis=-1)
        if arm.shape[-1] == 7:
            return arm
        raise KeyError(f"Got {arm_key} without {grip_key} and last dim is not 7.")

    action_keys = [k for k in response if "action" in k and k != "action_is_pad"]
    raise KeyError(
        "Server response has no usable action field. "
        f"Expected 'action' or '{arm_key}' + '{grip_key}'. Keys: {sorted(response.keys())}"
    )


def action_row_to_robot(row: np.ndarray) -> dict[str, float]:
    if row.shape[-1] < 7:
        raise ValueError(f"Expected 7-D action (6 joints + gripper), got shape {row.shape}")
    cmd = {f"j{i}.pos": float(row[i - 1]) for i in range(1, 7)}
    cmd["gripper.pos"] = float(row[6])
    return cmd


def make_robot(port: str, top_camera: int, wrist_camera: int, fps: int, speed_ratio: int):
    cfg = CRPArmConfig(
        port=port,
        use_gripper_feature=True,
        speed_ratio_on_connect=speed_ratio,
        cameras={
            "top": OpenCVCameraConfig(
                index_or_path=top_camera, width=640, height=480, fps=fps
            ),
            "wrist": OpenCVCameraConfig(
                index_or_path=wrist_camera, width=640, height=480, fps=fps
            ),
        },
    )
    return make_robot_from_config(cfg)


def run_episode(
    robot,
    policy,
    *,
    task: str,
    robo_name: str,
    chunk_size: int,
    fps: int,
    max_chunks: int,
    interactive: bool,
) -> int:
    policy.reset(robo_name)
    dt = 1.0 / fps
    total_steps = 0
    chunk_idx = 0

    while True:
        if max_chunks > 0 and chunk_idx >= max_chunks:
            break

        loop_start = time.perf_counter()
        raw_obs = robot.get_observation()
        payload = build_server_observation(raw_obs, task, chunk_size)
        response = policy.infer(payload)

        timing = response.get("server_timing", {})
        if timing:
            logger.info(
                "chunk=%d infer_ms=%.1f prev_total_ms=%s",
                chunk_idx,
                timing.get("infer_ms", float("nan")),
                timing.get("prev_total_ms", "n/a"),
            )

        chunk = extract_action_chunk(response)
        for step_in_chunk, row in enumerate(chunk):
            robot.send_action(action_row_to_robot(row))
            total_steps += 1
            elapsed = time.perf_counter() - loop_start
            target_time = (step_in_chunk + 1) * dt
            sleep_s = target_time - elapsed
            if sleep_s > 0:
                time.sleep(sleep_s)

        chunk_idx += 1
        if interactive:
            choice = input("Enter=next chunk, q=end episode: ").strip().lower()
            if choice == "q":
                break
        else:
            logger.info("chunk %d done (%d steps this chunk)", chunk_idx, len(chunk))

    return total_steps


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args()

    WebsocketClientPolicy = import_lingbot_client(args.lingbot_root)
    policy = WebsocketClientPolicy(host=args.host, port=args.port)
    robot = make_robot(
        args.robot_port, args.top_camera, args.wrist_camera, args.fps, args.speed_ratio
    )

    if not args.skip_confirm:
        print(
            "\n=== LingBot CRP deploy ===\n"
            f"  server:     ws://{args.host}:{args.port}\n"
            f"  robot IP:   {args.robot_port}\n"
            f"  task:       {args.task!r}\n"
            f"  cameras:    top={args.top_camera}, wrist={args.wrist_camera}\n"
            "Ensure workspace is clear and e-stop is reachable.\n"
        )
        input("Press Enter to connect the robot (Ctrl+C to abort)... ")

    try:
        robot.connect()
        for ep in range(args.episodes):
            logger.info("Episode %d/%d", ep + 1, args.episodes)
            steps = run_episode(
                robot,
                policy,
                task=args.task,
                robo_name=args.robo_name,
                chunk_size=args.chunk_size,
                fps=args.fps,
                max_chunks=args.max_chunks,
                interactive=args.interactive,
            )
            logger.info("Episode %d finished (%d steps)", ep + 1, steps)
    except KeyboardInterrupt:
        logger.info("Interrupted by user.")
    finally:
        if robot.is_connected:
            robot.disconnect()


if __name__ == "__main__":
    main()
