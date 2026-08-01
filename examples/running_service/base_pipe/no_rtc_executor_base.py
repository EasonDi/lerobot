#!/usr/bin/env python3

"""Shared sequential CRP deployment client for EAS HTTP policy services.

Not a direct entry point. Example consumer:
    PYTHONPATH=examples/running_service uv run python -m act.act_no_rtc \
        --server "$EAS_ENDPOINT" --token "$EAS_TOKEN" \
        --robot_type bi_crp_arm --left_arm_ip 192.168.0.101 --right_arm_ip 192.168.0.100 \
        --license_path license.key --fps 30 --steps 180
"""

from __future__ import annotations

import argparse
import base64
import json
import logging
import time
from abc import ABC
from io import BytesIO
from typing import Any

import numpy as np
import requests
import torch
from PIL import Image

from lerobot.cameras.opencv.configuration_opencv import OpenCVCameraConfig
from lerobot.robots import make_robot_from_config
from lerobot.robots.crp_arm.config_crp_arm import CRPArmConfig

PROTOCOL_VERSION = 1
CRP_JOINT_KEYS = tuple(f"j{i}.pos" for i in range(1, 7))
CRP_ACTION_KEYS = (*CRP_JOINT_KEYS, "gripper.pos")
BI_CRP_JOINT_KEYS = tuple(f"{side}_{key}" for side in ("left", "right") for key in CRP_JOINT_KEYS)
BI_CRP_ACTION_KEYS = (*BI_CRP_JOINT_KEYS, "left_gripper.pos", "right_gripper.pos")
logger = logging.getLogger(__name__)


def add_common_eas_arguments(
    parser: argparse.ArgumentParser, *, default_server: str, default_timeout: float
) -> None:
    parser.add_argument("--server", default=default_server)
    parser.add_argument("--token", default=None, help="Defaults to EAS_TOKEN.")
    parser.add_argument("--robot_address", "--robot_port", dest="robot_address", default="192.168.0.100")
    parser.add_argument("--robot_type", choices=("crp_arm", "bi_crp_arm"), default="crp_arm")
    parser.add_argument("--left_arm_ip", default="192.168.0.101")
    parser.add_argument("--right_arm_ip", default="192.168.0.100")
    parser.add_argument("--license_path", default="license.key")
    parser.add_argument("--top_camera", type=int, default=6)
    parser.add_argument("--wrist_camera", type=int, default=14)
    parser.add_argument("--speed_ratio", type=int, default=None)
    parser.add_argument("--steps", type=int, default=180, help="0 runs until Ctrl+C.")
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--print-action-chunks", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--actions_per_chunk", type=int, default=0)
    parser.add_argument("--request_timeout", type=float, default=default_timeout)
    parser.add_argument("--jpeg_quality", type=int, default=70)
    parser.add_argument("--allow_mock_server", action="store_true")
    parser.add_argument("--skip_confirm", action="store_true")


def encode_jpeg(image: np.ndarray, quality: int) -> dict[str, str]:
    output = BytesIO()
    Image.fromarray(image).save(output, format="JPEG", quality=quality)
    return {"encoding": "jpeg", "data": base64.b64encode(output.getvalue()).decode()}


def to_hwc_uint8(image: np.ndarray) -> np.ndarray:
    if image.ndim == 3 and image.shape[0] == 3 and image.shape[-1] != 3:
        image = np.transpose(image, (1, 2, 0))
    if image.dtype != np.uint8:
        image = (
            (np.clip(image, 0.0, 1.0) * 255.0).astype(np.uint8)
            if image.max() <= 1.0
            else image.astype(np.uint8)
        )
    return np.ascontiguousarray(image)


class EASNoRTCExecutor(ABC):
    """Template method for request-one-chunk, execute-one-chunk deployments."""

    policy_name: str

    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.task = ""

    def prepare_from_metadata(self, metadata: dict[str, Any]) -> None:
        del metadata

    def request_extras(self) -> dict[str, Any]:
        return {}

    def result_log_extras(self, result: dict[str, Any]) -> str:
        del result
        return ""

    def confirmation_extras(self) -> str:
        return ""

    def validate_args(self) -> None:
        if not self.args.server.startswith(("http://", "https://")):
            raise ValueError("--server/EAS_ENDPOINT must start with http:// or https://")
        if "/api/predict/" in self.args.server and not self.args.token:
            raise ValueError("EAS endpoint detected but EAS_TOKEN/--token is empty")
        if self.args.steps < 0:
            raise ValueError("--steps must be >= 0")
        if self.args.fps <= 0:
            raise ValueError("--fps must be positive")

    def make_session(self, *, content_type: bool = False) -> requests.Session:
        session = requests.Session()
        session.headers["Accept"] = "application/json"
        if content_type:
            session.headers["Content-Type"] = "application/json"
        if self.args.token:
            session.headers["Authorization"] = self.args.token
        return session

    @staticmethod
    def require_success(response: requests.Response) -> None:
        try:
            response.raise_for_status()
        except requests.HTTPError as exc:
            body = response.text.strip().replace("\n", " ")[:500]
            raise RuntimeError(
                f"{response.request.method} {response.url} returned HTTP "
                f"{response.status_code}: {body}"
            ) from exc

    def get_metadata(self) -> dict[str, Any]:
        with self.make_session() as session:
            health = session.get(f"{self.args.server.rstrip('/')}/health", timeout=self.args.request_timeout)
            self.require_success(health)
            if health.json().get("status") != "ok":
                raise ValueError(f"Unexpected health response: {health.text[:500]}")
            response = session.get(
                f"{self.args.server.rstrip('/')}/metadata", timeout=self.args.request_timeout
            )
            self.require_success(response)
            metadata = response.json()
        if metadata.get("protocol_version") != PROTOCOL_VERSION or metadata.get("policy") != self.policy_name:
            raise ValueError(f"Unsupported server metadata: {metadata}")
        return metadata

    def make_robot(self, features: dict[str, dict[str, Any]]):
        def camera_size(name: str) -> tuple[int, int]:
            key = f"observation.images.{name}"
            spec = features.get(key)
            if spec is None or spec["type"] != "VISUAL":
                raise ValueError(f"{self.policy_name.upper()} checkpoint must contain {key!r}")
            shape = tuple(spec["shape"])
            if len(shape) != 3 or shape[0] != 3:
                raise ValueError(f"Expected RGB CHW feature for {key}, got {shape}")
            return shape[2], shape[1]

        top_width, top_height = camera_size("top")
        wrist_width, wrist_height = camera_size("wrist")
        cameras = {
            "top": OpenCVCameraConfig(
                index_or_path=self.args.top_camera, width=top_width, height=top_height, fps=round(self.args.fps)
            ),
            "wrist": OpenCVCameraConfig(
                index_or_path=self.args.wrist_camera,
                width=wrist_width,
                height=wrist_height,
                fps=round(self.args.fps),
            ),
        }
        common = {
            "use_gripper_feature": True,
            "speed_ratio_on_connect": self.args.speed_ratio,
            "cameras": cameras,
        }
        if self.args.robot_type == "crp_arm":
            config = CRPArmConfig(port=self.args.robot_address, **common)
        else:
            from lerobot.robots.bi_crp_arm import BiCRPArmConfig

            config = BiCRPArmConfig(
                left_arm_ip=self.args.left_arm_ip,
                right_arm_ip=self.args.right_arm_ip,
                license_path=self.args.license_path,
                **common,
            )
        return make_robot_from_config(config)

    @property
    def joint_keys(self) -> tuple[str, ...]:
        return CRP_JOINT_KEYS if self.args.robot_type == "crp_arm" else BI_CRP_JOINT_KEYS

    @property
    def action_keys(self) -> tuple[str, ...]:
        return CRP_ACTION_KEYS if self.args.robot_type == "crp_arm" else BI_CRP_ACTION_KEYS

    def build_observation(
        self, raw: dict[str, Any], features: dict[str, dict[str, Any]]
    ) -> dict[str, np.ndarray]:
        state = np.asarray([float(raw[key]) for key in self.joint_keys], dtype=np.float32)
        observation: dict[str, np.ndarray] = {}
        for key, spec in features.items():
            shape = tuple(spec["shape"])
            if spec["type"] == "VISUAL":
                camera_name = key.rsplit(".", 1)[-1]
                if camera_name not in raw:
                    raise KeyError(f"CRP observation has no camera {camera_name!r}")
                image = to_hwc_uint8(np.asarray(raw[camera_name]))
                expected = (shape[1], shape[2], shape[0])
                if image.shape != expected:
                    raise ValueError(f"Camera {camera_name} expected {expected}, got {image.shape}")
                observation[key] = image
            elif spec["type"] == "STATE":
                if int(np.prod(shape)) != len(state):
                    raise ValueError(
                        f"{self.args.robot_type} state is {len(state)}-D but feature {key} has shape {shape}"
                    )
                observation[key] = state.reshape(shape)
            else:
                raise ValueError(f"CRP executor cannot provide {key!r} of type {spec['type']}")
        return observation

    def action_to_robot(self, action: torch.Tensor) -> dict[str, float]:
        values = action.detach().cpu().flatten().tolist()
        if len(values) != len(self.action_keys):
            raise ValueError(f"{self.args.robot_type} action must be {len(self.action_keys)}-D, got {len(values)}")
        return {key: float(value) for key, value in zip(self.action_keys, values, strict=True)}

    def request_action_chunk(
        self, session: requests.Session, observation: dict[str, np.ndarray], sequence_id: int
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        encode_start = time.perf_counter_ns()
        encoded = {
            key: encode_jpeg(value, self.args.jpeg_quality) if value.ndim == 3 else value.tolist()
            for key, value in observation.items()
        }
        encode_done = time.perf_counter_ns()
        payload = {
            "protocol_version": PROTOCOL_VERSION,
            "sequence_id": sequence_id,
            "captured_at_ns": time.time_ns(),
            "actions_per_chunk": self.actions_per_chunk,
            "observation": encoded,
            **self.request_extras(),
        }
        body = json.dumps(payload, separators=(",", ":")).encode()
        serialized = time.perf_counter_ns()
        start = time.perf_counter_ns()
        response = session.post(
            f"{self.args.server.rstrip('/')}/predict",
            data=body,
            timeout=self.args.request_timeout,
            stream=True,
        )
        headers = time.perf_counter_ns()
        response_body = response.content
        received = time.perf_counter_ns()
        self.require_success(response)
        result = response.json()
        if result["sequence_id"] != sequence_id:
            raise ValueError(f"Response sequence mismatch: sent={sequence_id}, got={result['sequence_id']}")
        actions = torch.tensor(result["actions"], dtype=torch.float32)
        if actions.ndim != 2 or actions.shape[1] != result["action_dim"]:
            raise ValueError(f"Invalid action chunk shape {tuple(actions.shape)}")
        parsed = time.perf_counter_ns()
        server_ms = float(result["server_ms"])
        logger.info(
            "%s_CHUNK_TRANSFER seq=%d chunk=%s upload_bytes=%d download_bytes=%d "
            "encode_ms=%.2f serialize_ms=%.2f upload_to_first_byte_ms=%.2f server_ms=%.2f "
            "transport_est_ms=%.2f download_ms=%.2f parse_ms=%.2f total_ms=%.2f%s",
            self.policy_name.upper(), sequence_id, tuple(actions.shape), len(body), len(response_body),
            (encode_done - encode_start) / 1e6, (serialized - encode_done) / 1e6,
            (headers - start) / 1e6, server_ms, (headers - start) / 1e6 - server_ms,
            (received - headers) / 1e6, (parsed - received) / 1e6,
            (parsed - encode_start) / 1e6, self.result_log_extras(result),
        )
        return actions, result

    def run(self) -> None:
        self.validate_args()
        metadata = self.get_metadata()
        self.prepare_from_metadata(metadata)
        if metadata["mock"] and not self.args.allow_mock_server:
            raise ValueError("Refusing to send mock actions to a real CRP arm; use --allow_mock_server.")
        if metadata["action_dim"] != len(self.action_keys):
            raise ValueError(
                f"{self.args.robot_type} requires a {len(self.action_keys)}-D action, "
                f"got {metadata['action_dim']}"
            )
        self.actions_per_chunk = self.args.actions_per_chunk or metadata["actions_per_chunk"]
        if not 1 <= self.actions_per_chunk <= metadata["chunk_size"]:
            raise ValueError(f"actions_per_chunk must be in [1, {metadata['chunk_size']}]")

        robot = self.make_robot(metadata["input_features"])
        session = self.make_session(content_type=True)
        period = 1.0 / self.args.fps
        completed_steps = 0
        sequence_id = 0
        if not self.args.skip_confirm:
            address = (
                self.args.robot_address
                if self.args.robot_type == "crp_arm"
                else f"{self.args.left_arm_ip}, {self.args.right_arm_ip}"
            )
            print(
                f"\n=== {self.policy_name.upper()} CRP deploy (no RTC) ===\n"
                f"  server:       {self.args.server}\n{self.confirmation_extras()}"
                f"  robot:        {self.args.robot_type}\n"
                f"  address:      {address}\n"
                f"  cameras:      top={self.args.top_camera}, wrist={self.args.wrist_camera}\n"
                f"  fps:          {self.args.fps}\n"
                f"  chunk size:   {self.actions_per_chunk}\n"
                f"  steps:        {self.args.steps or 'continuous until Ctrl+C'}\n"
                "Ensure the workspace is clear and the e-stop is reachable.\n"
            )
            input("Press Enter to connect and power the CRP arm (Ctrl+C to abort)... ")

        try:
            robot.connect()
            while self.args.steps == 0 or completed_steps < self.args.steps:
                chunk_start = time.perf_counter_ns()
                raw = robot.get_observation()
                captured = time.perf_counter_ns()
                observation = self.build_observation(raw, metadata["input_features"])
                observation_ready = time.perf_counter_ns()
                actions, result = self.request_action_chunk(session, observation, sequence_id)
                actions_ready = time.perf_counter_ns()
                sequence_id += 1
                if self.args.print_action_chunks:
                    logger.info(
                        "ACTION_CHUNK seq=%d columns=%s raw_shape=%s%s\n%s",
                        result["sequence_id"], self.action_keys, tuple(actions.shape),
                        self.result_log_extras(result),
                        np.array2string(actions.numpy(), precision=5, threshold=np.inf, max_line_width=200),
                    )
                first_action = None
                execution_start = None
                send_total_ms = send_max_ms = max_overrun_ms = 0.0
                executed_rows = 0
                for row_index, action in enumerate(actions):
                    if self.args.steps and completed_steps >= self.args.steps:
                        break
                    tick = time.perf_counter_ns()
                    first_action = tick if first_action is None else first_action
                    execution_start = tick if execution_start is None else execution_start
                    robot.send_action(self.action_to_robot(action))
                    send_ms = (time.perf_counter_ns() - tick) / 1e6
                    send_total_ms += send_ms
                    send_max_ms = max(send_max_ms, send_ms)
                    executed_rows += 1
                    completed_steps += 1
                    if completed_steps <= 5 or completed_steps % max(1, round(self.args.fps)) == 0:
                        logger.info("step=%d chunk_seq=%d row=%d/%d action_head=%s", completed_steps - 1,
                                    result["sequence_id"], row_index, len(actions) - 1,
                                    np.round(action[:3].numpy(), 4).tolist())
                    elapsed = (time.perf_counter_ns() - tick) / 1e9
                    max_overrun_ms = max(max_overrun_ms, (elapsed - period) * 1e3)
                    time.sleep(max(0.0, period - elapsed))
                done = time.perf_counter_ns()
                if executed_rows and first_action is not None and execution_start is not None:
                    logger.info(
                        "%s_CHUNK_LATENCY seq=%d rows=%d observation_capture_ms=%.2f "
                        "observation_build_ms=%.2f observation_to_actions_ready_ms=%.2f "
                        "actions_ready_to_first_send_ms=%.2f execution_ms=%.2f expected_execution_ms=%.2f "
                        "send_action_avg_ms=%.2f send_action_max_ms=%.2f max_step_overrun_ms=%.2f",
                        self.policy_name.upper(), result["sequence_id"], executed_rows,
                        (captured - chunk_start) / 1e6, (observation_ready - captured) / 1e6,
                        (actions_ready - chunk_start) / 1e6, (first_action - actions_ready) / 1e6,
                        (done - execution_start) / 1e6, executed_rows * period * 1e3,
                        send_total_ms / executed_rows, send_max_ms, max(0.0, max_overrun_ms),
                    )
        except KeyboardInterrupt:
            logger.info("Interrupted by user")
        finally:
            session.close()
            if robot.is_connected:
                robot.disconnect()
        logger.info("CRP execution finished without RTC: steps=%d", completed_steps)
