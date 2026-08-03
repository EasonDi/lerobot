#!/usr/bin/env python3

"""ACT implementation of the shared EAS HTTP action-chunk service.

Example:
    PYTHONPATH=examples/running_service uv run python -m act.act_http_server \
        --host 127.0.0.1 --port 8000 \
        --policy_path outputs/train/act/checkpoints/last/pretrained_model --device cuda
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

import numpy as np
import torch

from base_pipe.http_service_base import (
    ActionChunkHTTPServer,
    ActionChunkService,
    serve_action_service,
)
from lerobot.policies.act import ACTPolicy
from lerobot.policies.utils import prepare_observation_for_inference


class ACTService(ActionChunkService):
    policy_name = "act"

    def _load_policy(self, policy_path: Path) -> None:
        path = str(policy_path.resolve())
        self.policy = ACTPolicy.from_pretrained(path, local_files_only=True)
        self.configure_from_policy(path)

    def _predict_real(
        self, observation: dict[str, np.ndarray], requested: int, payload: dict[str, Any]
    ) -> tuple[np.ndarray, dict[str, Any]]:
        del payload
        with torch.inference_mode():
            batch = self.preprocessor(prepare_observation_for_inference(observation, self.device))
            chunk = self.policy.predict_action_chunk(batch)[:, :requested]
            return self.postprocess_chunk(chunk), {}

ACTHTTPServer = ActionChunkHTTPServer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="HTTP action-chunk server for real or simulated ACT inference.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--policy_path", type=Path)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--mock", action="store_true")
    parser.add_argument("--mock_robot_type", choices=("crp_arm", "bi_crp_arm"), default="crp_arm")
    parser.add_argument("--chunk_size", type=int, default=50)
    parser.add_argument("--latency_ms", type=float, default=0.0)
    parser.add_argument("--max_body_mb", type=float, default=8.0)
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args()
    service = ACTService(
        policy_path=args.policy_path,
        device=args.device,
        mock=args.mock,
        mock_robot_type=args.mock_robot_type,
        chunk_size=args.chunk_size,
        latency_ms=args.latency_ms,
    )
    serve_action_service(service, args.host, args.port, args.max_body_mb)


if __name__ == "__main__":
    main()
