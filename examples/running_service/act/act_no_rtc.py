#!/usr/bin/env python3

"""CRP ACT deployment through EAS, executing action chunks sequentially.

Example:
    PYTHONPATH=examples/running_service uv run python -m act.act_no_rtc \
        --server http://127.0.0.1:8000 \
        --robot_type crp_arm --robot_address 192.168.0.100 --fps 30 --steps 180
"""

import argparse
import logging
import os

from base_pipe.no_rtc_executor_base import EASNoRTCExecutor, add_common_eas_arguments


class ACTNoRTCExecutor(EASNoRTCExecutor):
    policy_name = "act"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="CRP arm EAS ACT executor without RTC.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    add_common_eas_arguments(
        parser,
        default_server=os.environ.get("EAS_ENDPOINT", "http://127.0.0.1:8000"),
        default_timeout=15.0,
    )
    args = parser.parse_args()
    if args.token is None:
        args.token = os.environ.get("EAS_TOKEN", "")
    return args


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", force=True)
    ACTNoRTCExecutor(parse_args()).run()


if __name__ == "__main__":
    main()
