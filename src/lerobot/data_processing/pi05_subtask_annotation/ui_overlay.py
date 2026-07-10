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

"""OpenCV overlay helpers for subtask annotation playback."""

from __future__ import annotations

import cv2
import numpy as np

from .episode_loader import compose_camera_grid
from .segments import transitions_to_segments


def _segment_color(index: int) -> tuple[int, int, int]:
    palette = [
        (80, 180, 255),
        (120, 220, 120),
        (180, 140, 255),
        (100, 220, 220),
        (160, 160, 255),
        (200, 180, 120),
        (255, 160, 160),
        (180, 255, 180),
    ]
    return palette[index % len(palette)]


def render_annotation_overlay(
    image_bgr: np.ndarray,
    *,
    episode_index: int,
    total_episodes: int,
    frame_index: int,
    episode_length: int,
    dataset_fps: float,
    playback_speed: float,
    task_text: str,
    current_subtask: str,
    subtask_vocab: list[str],
    transitions: list[dict[str, int | str]],
    paused: bool,
    num_cameras: int = 1,
) -> tuple[np.ndarray, tuple[int, int, int]]:
    """Render overlay; returns image and timeline bar bounds (y0, y1, width)."""
    canvas = image_bgr.copy()
    height, width = canvas.shape[:2]

    segments = transitions_to_segments(
        transitions,
        episode_length,
        default_subtask=subtask_vocab[0],
    )

    bar_height = max(18, height // 28)
    bar_y = height - bar_height - 8
    bar_y1 = bar_y + bar_height
    for idx, segment in enumerate(segments):
        x0 = int(width * segment.start_frame / max(episode_length, 1))
        x1 = int(width * segment.end_frame / max(episode_length, 1))
        color = _segment_color(idx)
        cv2.rectangle(canvas, (x0, bar_y), (max(x1, x0 + 2), bar_y1), color, -1)

    cursor_x = int(width * frame_index / max(episode_length - 1, 1))
    cv2.line(canvas, (cursor_x, bar_y - 4), (cursor_x, bar_y1 + 4), (255, 255, 255), 2)

    timestamp_s = frame_index / dataset_fps if dataset_fps > 0 else 0.0
    header = (
        f"Ep {episode_index + 1}/{total_episodes}  "
        f"frame {frame_index}/{episode_length - 1}  "
        f"t={timestamp_s:0.1f}s  "
        f"speed {playback_speed:.2f}x  "
        f"{'PAUSED' if paused else 'PLAY'}  "
        f"cameras={num_cameras}"
    )
    _draw_text_block(
        canvas,
        lines=[
            header,
            f"task: {task_text[:120]}",
            f"subtask: {current_subtask}",
            "keys: 1-9 subtask | Space pause | </> step | [/] speed | -/+ jump 5s",
            "Enter save | R reset | Z undo | S skip | Q quit | click timeline to scrub",
        ]
        + [f"  [{i + 1}] {label[:60]}" for i, label in enumerate(subtask_vocab[:9])],
        origin=(12, 28),
    )
    return canvas, (bar_y - 4, bar_y1 + 4, width)


def render_multicamera_overlay(
    camera_images_rgb: dict[str, np.ndarray],
    **kwargs,
) -> tuple[np.ndarray, tuple[int, int, int]]:
    composite_rgb = compose_camera_grid(camera_images_rgb)
    composite_bgr = cv2.cvtColor(composite_rgb, cv2.COLOR_RGB2BGR)
    return render_annotation_overlay(
        composite_bgr,
        num_cameras=len(camera_images_rgb),
        **kwargs,
    )


def _draw_text_block(image_bgr: np.ndarray, lines: list[str], origin: tuple[int, int]) -> None:
    x, y = origin
    line_height = 22
    max_width = min(image_bgr.shape[1] - 16, max(len(line) for line in lines) * 10 + 20)
    block_height = line_height * len(lines) + 12
    overlay = image_bgr.copy()
    cv2.rectangle(overlay, (x - 8, y - 20), (x - 8 + max_width, y - 20 + block_height), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.55, image_bgr, 0.45, 0, image_bgr)
    for idx, line in enumerate(lines):
        cv2.putText(
            image_bgr,
            line,
            (x, y + idx * line_height),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (240, 240, 240),
            1,
            cv2.LINE_AA,
        )
