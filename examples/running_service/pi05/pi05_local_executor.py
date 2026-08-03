#!/usr/bin/env python3

"""Compatibility entry point for PI05 inference on localhost.

Example:
    PYTHONPATH=examples/running_service uv run python -m pi05.pi05_local_executor \
        --task "pick up the cube" \
        --robot_type crp_arm --robot_address 192.168.0.100 --fps 30 --steps 180
"""

from .pi05_no_rtc import main


if __name__ == "__main__":
    main("http://127.0.0.1:8002")
