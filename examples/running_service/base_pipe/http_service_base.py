#!/usr/bin/env python3

"""Shared HTTP action-chunk service primitives for EAS deployments.

Not a direct entry point. Example consumer:
    PYTHONPATH=examples/running_service uv run python -m act.act_http_server \
        --host 0.0.0.0 --port 8000 \
        --policy_path outputs/train/act/checkpoints/last/pretrained_model --device cuda
"""

from __future__ import annotations

import base64
import json
import logging
import threading
import time
from abc import ABC, abstractmethod
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

PROTOCOL_VERSION = 1
logger = logging.getLogger(__name__)


def decode_observation(
    payload: dict[str, Any], features: dict[str, dict[str, Any]]
) -> dict[str, np.ndarray]:
    wire_observation = payload.get("observation")
    if not isinstance(wire_observation, dict):
        raise ValueError("'observation' must be an object")
    unknown = set(wire_observation) - set(features)
    missing = set(features) - set(wire_observation)
    if unknown or missing:
        raise ValueError(f"Observation key mismatch: missing={sorted(missing)}, unknown={sorted(unknown)}")

    observation: dict[str, np.ndarray] = {}
    for key, spec in features.items():
        value = wire_observation[key]
        expected = tuple(spec["shape"])
        if spec["type"] == "VISUAL":
            if not isinstance(value, dict) or value.get("encoding") != "jpeg":
                raise ValueError(f"{key} must be a JPEG object")
            raw = base64.b64decode(value["data"], validate=True)
            image = np.asarray(Image.open(BytesIO(raw)).convert("RGB"), dtype=np.uint8)
            expected_hwc = (expected[1], expected[2], expected[0])
            if expected[0] != 3 or image.shape != expected_hwc:
                raise ValueError(f"{key} shape mismatch: expected HWC={expected_hwc}, got {image.shape}")
            observation[key] = image
        else:
            array = np.asarray(value, dtype=np.float32)
            if array.shape != expected:
                raise ValueError(f"{key} shape mismatch: expected {expected}, got {array.shape}")
            observation[key] = array
    return observation


class ActionChunkService(ABC):
    """Policy-independent implementation of the versioned EAS wire contract."""

    policy_name: str

    def __init__(
        self,
        *,
        policy_path: Path | None,
        device: str,
        mock: bool,
        mock_robot_type: str,
        chunk_size: int,
        latency_ms: float,
    ) -> None:
        if mock == (policy_path is not None):
            raise ValueError("Choose exactly one of --mock or --policy_path")
        if chunk_size <= 0:
            raise ValueError("--chunk_size must be positive")
        if mock_robot_type not in {"crp_arm", "bi_crp_arm"}:
            raise ValueError(f"Unsupported mock robot type: {mock_robot_type}")
        self.device = torch.device(device)
        self.latency_s = max(0.0, latency_ms / 1000.0)
        self.lock = threading.Lock()
        self.mock = mock
        self.policy = None
        self.preprocessor = None
        self.postprocessor = None
        if mock:
            self.input_features = {
                "observation.images.top": {"type": "VISUAL", "shape": [3, 480, 640]},
                "observation.images.wrist": {"type": "VISUAL", "shape": [3, 480, 640]},
                "observation.state": {
                    "type": "STATE",
                    "shape": [6 if mock_robot_type == "crp_arm" else 12],
                },
            }
            self.action_dim = 7 if mock_robot_type == "crp_arm" else 14
            self.chunk_size = chunk_size
            self.actions_per_chunk = chunk_size
        else:
            assert policy_path is not None
            self._load_policy(policy_path)

    @abstractmethod
    def _load_policy(self, policy_path: Path) -> None:
        pass

    @abstractmethod
    def _predict_real(
        self, observation: dict[str, np.ndarray], requested: int, payload: dict[str, Any]
    ) -> tuple[np.ndarray, dict[str, Any]]:
        pass

    def metadata_extras(self) -> dict[str, Any]:
        return {}

    def validate_payload(self, payload: dict[str, Any]) -> None:
        del payload

    def metadata(self) -> dict[str, Any]:
        return {
            "protocol_version": PROTOCOL_VERSION,
            "policy": self.policy_name,
            "mock": self.mock,
            "input_features": self.input_features,
            "action_dim": self.action_dim,
            "chunk_size": self.chunk_size,
            "actions_per_chunk": self.actions_per_chunk,
            **self.metadata_extras(),
        }

    def predict(self, payload: dict[str, Any]) -> dict[str, Any]:
        if payload.get("protocol_version") != PROTOCOL_VERSION:
            raise ValueError(f"Unsupported protocol_version; expected {PROTOCOL_VERSION}")
        sequence_id = int(payload["sequence_id"])
        self.validate_payload(payload)
        observation = decode_observation(payload, self.input_features)
        requested = int(payload.get("actions_per_chunk", self.actions_per_chunk))
        if not 1 <= requested <= self.chunk_size:
            raise ValueError(f"actions_per_chunk must be in [1, {self.chunk_size}], got {requested}")

        start = time.perf_counter()
        with self.lock:
            if self.mock:
                actions = self._mock_actions(observation, sequence_id, requested)
                extras: dict[str, Any] = {}
            else:
                actions, extras = self._predict_real(observation, requested, payload)
            if self.latency_s:
                time.sleep(self.latency_s)
        return {
            "protocol_version": PROTOCOL_VERSION,
            "sequence_id": sequence_id,
            "actions": actions.tolist(),
            "action_dim": self.action_dim,
            "server_ms": (time.perf_counter() - start) * 1000.0,
            **extras,
        }

    def _mock_actions(
        self, observation: dict[str, np.ndarray], sequence_id: int, requested: int
    ) -> np.ndarray:
        state = observation["observation.state"]
        phase = sequence_id * 0.15 + np.arange(requested, dtype=np.float32) * 0.04
        actions = np.zeros((requested, self.action_dim), dtype=np.float32)
        actions[:, : len(state)] = state + 0.03 * np.sin(phase)[:, None]
        actions[:, len(state) :] = 0.5 + 0.2 * np.sin(phase)[:, None]
        return actions

    def configure_from_policy(self, path: str) -> None:
        from lerobot.policies import make_pre_post_processors

        assert self.policy is not None
        self.policy.to(self.device)
        self.policy.eval()
        self.preprocessor, self.postprocessor = make_pre_post_processors(
            self.policy.config,
            pretrained_path=path,
            preprocessor_overrides={"device_processor": {"device": str(self.device)}},
            postprocessor_overrides={"device_processor": {"device": "cpu"}},
        )
        self.input_features = {
            key: {"type": feature.type.value, "shape": list(feature.shape)}
            for key, feature in self.policy.config.input_features.items()
        }
        outputs = list(self.policy.config.output_features.values())
        if len(outputs) != 1:
            raise ValueError(f"Expected one {self.policy_name.upper()} output feature, got {len(outputs)}")
        self.action_dim = outputs[0].shape[-1]
        self.chunk_size = self.policy.config.chunk_size
        self.actions_per_chunk = self.policy.config.n_action_steps

    def postprocess_chunk(self, chunk: torch.Tensor) -> np.ndarray:
        processed = [self.postprocessor(chunk[:, i, :]) for i in range(chunk.shape[1])]
        return torch.stack(processed, dim=1).squeeze(0).detach().cpu().numpy()


class ActionChunkRequestHandler(BaseHTTPRequestHandler):
    server: "ActionChunkHTTPServer"

    def do_GET(self) -> None:  # noqa: N802
        if self.path == "/health":
            self._send_json(HTTPStatus.OK, {"status": "ok"})
        elif self.path == "/metadata":
            self._send_json(HTTPStatus.OK, self.server.service.metadata())
        else:
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "not found"})

    def do_POST(self) -> None:  # noqa: N802
        if self.path != "/predict":
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "not found"})
            return
        try:
            content_length = int(self.headers.get("Content-Length", "0"))
            if not 0 < content_length <= self.server.max_body_bytes:
                raise ValueError(f"Invalid request size {content_length}; max={self.server.max_body_bytes} bytes")
            payload = json.loads(self.rfile.read(content_length))
            self._send_json(HTTPStatus.OK, self.server.service.predict(payload))
        except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
        except Exception as exc:
            logger.exception("Inference failed")
            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})

    def _send_json(self, status: HTTPStatus, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, separators=(",", ":")).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: Any) -> None:
        logger.info("%s - %s", self.client_address[0], format % args)


class ActionChunkHTTPServer(ThreadingHTTPServer):
    def __init__(
        self, address: tuple[str, int], service: ActionChunkService, max_body_bytes: int
    ) -> None:
        super().__init__(address, ActionChunkRequestHandler)
        self.service = service
        self.max_body_bytes = max_body_bytes


def serve_action_service(
    service: ActionChunkService, host: str, port: int, max_body_mb: float
) -> None:
    server = ActionChunkHTTPServer(
        (host, port), service, max_body_bytes=int(max_body_mb * 1024 * 1024)
    )
    logger.info("%s HTTP server listening on http://%s:%d", service.policy_name.upper(), host, port)
    logger.info("metadata=%s", service.metadata())
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        logger.info("Interrupted")
    finally:
        server.server_close()
