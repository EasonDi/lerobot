#!/usr/bin/env python

# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or governing permissions and
# limitations under the License.

"""Upsample sparse ArUco→CRP EE targets (~camera fps) to a fixed GP command rate.

ArUco / camera measurements arrive sparsely (e.g. 30 Hz). This streamer:
  1. low-pass filters each new sample,
  2. starts an interpolation segment from the last *sent* command to the filtered target,
  3. drains that segment on a dedicated thread at ``stream_hz`` (default 100 Hz).

Recording should stay at dataset fps; only GP/GOT traffic is upsampled.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable

from lerobot.utils.robot_utils import precise_sleep

logger = logging.getLogger(__name__)


def _wrap_deg(delta: float) -> float:
    return (float(delta) + 180.0) % 360.0 - 180.0


def _lerp_ee6(a: list[float], b: list[float], u: float) -> list[float]:
    u = max(0.0, min(1.0, float(u)))
    out: list[float] = []
    for i in range(6):
        if i >= 3:
            out.append(float(a[i]) + u * _wrap_deg(float(b[i]) - float(a[i])))
        else:
            out.append(float(a[i]) + u * (float(b[i]) - float(a[i])))
    return out


def _smoothstep(u: float) -> float:
    u = max(0.0, min(1.0, float(u)))
    return u * u * (3.0 - 2.0 * u)


def _lerp_got(a: float, b: float, u: float) -> int:
    u = max(0.0, min(1.0, float(u)))
    return int(round(float(a) + u * (float(b) - float(a))))


class ArucoCrpGpStreamer:
    """Thread that sends interpolated GP end-poses at a fixed rate."""

    def __init__(
        self,
        send_ee: Callable[[list[float]], None],
        send_got: Callable[[int], None] | None = None,
        *,
        stream_hz: float = 100.0,
        default_segment_s: float = 1.0 / 30.0,
        target_lpf_alpha: float = 0.45,
        gripper_lpf_alpha: float = 0.45,
        use_smoothstep: bool = True,
    ):
        if stream_hz <= 0:
            raise ValueError("stream_hz must be > 0")
        if default_segment_s <= 0:
            raise ValueError("default_segment_s must be > 0")
        self._send_ee = send_ee
        self._send_got = send_got
        self.stream_hz = float(stream_hz)
        self.default_segment_s = float(default_segment_s)
        self.target_lpf_alpha = float(max(0.0, min(1.0, target_lpf_alpha)))
        self.gripper_lpf_alpha = float(max(0.0, min(1.0, gripper_lpf_alpha)))
        self.use_smoothstep = bool(use_smoothstep)

        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

        self._filt_ee: list[float] | None = None
        self._filt_got: float | None = None
        self._cmd_ee: list[float] | None = None
        self._cmd_got: int | None = None
        self._seg_from: list[float] | None = None
        self._seg_to: list[float] | None = None
        self._seg_got_from: float = 1000.0
        self._seg_got_to: float = 1000.0
        self._seg_t0: float = 0.0
        self._seg_dur: float = self.default_segment_s
        self._last_sample_t: float | None = None
        self._last_got_sent: int | None = None

    @property
    def latest_cmd(self) -> tuple[list[float], int]:
        with self._lock:
            ee = list(self._cmd_ee) if self._cmd_ee is not None else [0.0] * 6
            got = int(self._cmd_got if self._cmd_got is not None else 1000)
            return ee, got

    def start(self, ee6: list[float] | tuple[float, ...], got0: int = 1000) -> None:
        if self._thread is not None and self._thread.is_alive():
            raise RuntimeError("ArucoCrpGpStreamer already running")
        self.snap(ee6, got0)
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="aruco_gp_streamer", daemon=True)
        self._thread.start()
        logger.info(
            "ArUco GP streamer started at %.1f Hz (segment≈%.0f ms, ee_lpf=%.2f)",
            self.stream_hz,
            self.default_segment_s * 1000.0,
            self.target_lpf_alpha,
        )

    def stop(self, timeout_s: float = 2.0) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=timeout_s)
            self._thread = None

    def snap(self, ee6: list[float] | tuple[float, ...], got0: int) -> None:
        """Hard-set filter + command (episode start / clutch engage)."""
        ee = [float(x) for x in ee6[:6]]
        got = float(got0)
        now = time.perf_counter()
        with self._lock:
            self._filt_ee = ee[:]
            self._filt_got = got
            self._cmd_ee = ee[:]
            self._cmd_got = int(round(got))
            self._seg_from = ee[:]
            self._seg_to = ee[:]
            self._seg_got_from = got
            self._seg_got_to = got
            self._seg_t0 = now
            self._seg_dur = self.default_segment_s
            self._last_sample_t = now

    def set_sample(self, ee6: list[float] | tuple[float, ...], got0: int) -> None:
        """New sparse ArUco-mapped target: LPF, then re-segment from current command."""
        ee = [float(x) for x in ee6[:6]]
        got = float(got0)
        now = time.perf_counter()
        with self._lock:
            alpha = self.target_lpf_alpha
            g_alpha = self.gripper_lpf_alpha
            if self._filt_ee is None:
                self._filt_ee = ee[:]
                self._filt_got = got
            else:
                self._filt_ee = _lerp_ee6(self._filt_ee, ee, alpha)
                assert self._filt_got is not None
                self._filt_got = (1.0 - g_alpha) * self._filt_got + g_alpha * got

            if self._last_sample_t is not None:
                dt = now - self._last_sample_t
                # Clamp so a hitch does not stretch one segment for seconds.
                self._seg_dur = max(1.0 / self.stream_hz, min(0.2, dt if dt > 1e-4 else self.default_segment_s))
            else:
                self._seg_dur = self.default_segment_s
            self._last_sample_t = now

            from_ee = list(self._cmd_ee) if self._cmd_ee is not None else list(self._filt_ee)
            from_got = float(self._cmd_got if self._cmd_got is not None else self._filt_got)
            self._seg_from = from_ee
            self._seg_to = list(self._filt_ee)
            self._seg_got_from = from_got
            self._seg_got_to = float(self._filt_got)
            self._seg_t0 = now

    def _eval_locked(self, now: float) -> tuple[list[float], int]:
        assert self._seg_from is not None and self._seg_to is not None
        u = (now - self._seg_t0) / self._seg_dur if self._seg_dur > 0 else 1.0
        u = max(0.0, min(1.0, u))
        if self.use_smoothstep:
            u = _smoothstep(u)
        ee = _lerp_ee6(self._seg_from, self._seg_to, u)
        got = _lerp_got(self._seg_got_from, self._seg_got_to, u)
        self._cmd_ee = ee
        self._cmd_got = got
        return ee, got

    def _run(self) -> None:
        period = 1.0 / self.stream_hz
        t_next = time.perf_counter()
        while not self._stop.is_set():
            now = time.perf_counter()
            try:
                with self._lock:
                    ee, got = self._eval_locked(now)
                self._send_ee(ee)
                if self._send_got is not None and got != self._last_got_sent:
                    self._send_got(got)
                    self._last_got_sent = got
            except Exception:
                logger.exception("ArUco GP streamer send failed")

            t_next += period
            dt = t_next - time.perf_counter()
            if dt > 0:
                precise_sleep(dt)
            else:
                t_next = time.perf_counter()
