#!/usr/bin/env python3

"""Run PI05 action chunks on a CRP or bi-CRP arm through local HTTP or EAS.

Example (Alibaba Cloud EAS + bi-CRP):
    PYTHONPATH=examples/running_service uv run python -m pi05.pi05_no_rtc \
        --server "$EAS_ENDPOINT" --token "$EAS_TOKEN" \
        --task "pick up the cube" --robot_type bi_crp_arm \
        --left_arm_ip 192.168.0.101 --right_arm_ip 192.168.0.100 --license_path license.key
"""

import argparse
import logging
import os
from typing import Any

from base_pipe.no_rtc_executor_base import EASNoRTCExecutor, add_common_eas_arguments


class PI05NoRTCExecutor(EASNoRTCExecutor):
    policy_name = "pi05"

    def prepare_from_metadata(self, metadata: dict[str, Any]) -> None:
        self.task = self.args.task.strip() or str(metadata.get("default_task", "")).strip()
        if not self.task:
            raise ValueError("PI05 requires --task or a server-side default task")

    def request_extras(self) -> dict[str, Any]:
        return {"task": self.task}

    def result_log_extras(self, result: dict[str, Any]) -> str:
        return f" task={result.get('task', self.task)!r} predicted_subtask={result.get('predicted_subtask')!r}"

    def confirmation_extras(self) -> str:
        return f"  task:         {self.task}\n"


def parse_args(default_server: str | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="CRP/bi-CRP PI05 executor through a local server or Alibaba Cloud EAS.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    add_common_eas_arguments(
        parser,
        default_server=default_server or os.environ.get("EAS_ENDPOINT", "http://127.0.0.1:8002"),
        default_timeout=60.0,
    )
    parser.add_argument("--task", default="")
    args = parser.parse_args()
    if args.token is None:
        args.token = os.environ.get("EAS_TOKEN", "")
    return args


def main(default_server: str | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", force=True)
    PI05NoRTCExecutor(parse_args(default_server)).run()


if __name__ == "__main__":
    main()
