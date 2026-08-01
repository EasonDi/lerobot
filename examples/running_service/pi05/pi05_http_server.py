#!/usr/bin/env python3

"""PI05 implementation of the shared EAS HTTP action-chunk service.

Example:
    PYTHONPATH=examples/running_service uv run python -m pi05.pi05_http_server \
        --host 127.0.0.1 --port 8002 \
        --policy_path outputs/train/pi05/checkpoints/last/pretrained_model --device cuda --task "pick up the cube"
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

import numpy as np
import torch

from base_pipe.http_service_base import ActionChunkHTTPServer, ActionChunkService, serve_action_service
from lerobot.policies.pi05 import PI05Policy
from lerobot.policies.utils import prepare_observation_for_inference

logger = logging.getLogger(__name__)


class PI05Service(ActionChunkService):
    policy_name = "pi05"

    def __init__(self, *, default_task: str, **kwargs: Any) -> None:
        self.default_task = default_task.strip()
        self.hierarchical_inference = False
        self.enable_subtask_loss = False
        super().__init__(**kwargs)

    def _load_policy(self, policy_path: Path) -> None:
        path = str(policy_path.resolve())
        logger.info("Loading PI05 checkpoint from %s", path)
        self.policy = PI05Policy.from_pretrained(path, local_files_only=True)
        self.policy.config.device = str(self.device)
        self.configure_from_policy(path)
        self.hierarchical_inference = bool(getattr(self.policy.config, "hierarchical_inference", False))
        self.enable_subtask_loss = bool(getattr(self.policy.config, "enable_subtask_loss", False))
        if not self.default_task:
            logger.warning("No default task configured; each request must include 'task'.")

    def _resolve_task(self, payload: dict[str, Any]) -> str:
        task = payload.get("task", self.default_task)
        if not isinstance(task, str) or not task.strip():
            raise ValueError("PI05 requires a non-empty language task")
        return task.strip()

    def validate_payload(self, payload: dict[str, Any]) -> None:
        self._resolve_task(payload)

    def metadata_extras(self) -> dict[str, Any]:
        return {
            "default_task": self.default_task,
            "requires_task": True,
            "hierarchical_inference": self.hierarchical_inference,
            "enable_subtask_loss": self.enable_subtask_loss,
        }

    def _predict_real(
        self, observation: dict[str, np.ndarray], requested: int, payload: dict[str, Any]
    ) -> tuple[np.ndarray, dict[str, Any]]:
        task = self._resolve_task(payload)
        with torch.inference_mode():
            batch = self.preprocessor(
                prepare_observation_for_inference(observation, self.device, task=task)
            )
            chunk = self.policy.predict_action_chunk(batch)[:, :requested]
            extras: dict[str, Any] = {"task": task}
            predicted_subtask = getattr(self.policy, "last_predicted_subtask", None)
            if predicted_subtask is not None:
                extras["predicted_subtask"] = predicted_subtask
            return self.postprocess_chunk(chunk), extras

    def predict(self, payload: dict[str, Any]) -> dict[str, Any]:
        result = super().predict(payload)
        # Mock responses retain the same task contract as real inference.
        result.setdefault("task", self._resolve_task(payload))
        return result


PI05HTTPServer = ActionChunkHTTPServer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="HTTP action-chunk server for real or simulated PI05 inference.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8002)
    parser.add_argument("--policy_path", type=Path)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--task", default="")
    parser.add_argument("--mock", action="store_true")
    parser.add_argument("--mock_robot_type", choices=("crp_arm", "bi_crp_arm"), default="crp_arm")
    parser.add_argument("--chunk_size", type=int, default=50)
    parser.add_argument("--latency_ms", type=float, default=0.0)
    parser.add_argument("--max_body_mb", type=float, default=8.0)
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args()
    service = PI05Service(
        policy_path=args.policy_path,
        device=args.device,
        mock=args.mock,
        mock_robot_type=args.mock_robot_type,
        chunk_size=args.chunk_size,
        latency_ms=args.latency_ms,
        default_task=args.task,
    )
    serve_action_service(service, args.host, args.port, args.max_body_mb)


if __name__ == "__main__":
    main()
