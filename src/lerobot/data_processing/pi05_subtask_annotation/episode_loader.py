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

"""Shared episode loading and multi-camera layout helpers."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import cv2
import numpy as np

if TYPE_CHECKING:
    from lerobot.datasets import LeRobotDataset
    from lerobot.datasets.dataset_metadata import LeRobotDatasetMetadata


def tensor_to_rgb(image) -> np.ndarray:
    import torch

    if isinstance(image, torch.Tensor):
        arr = image.detach().cpu()
        if arr.dtype.is_floating_point:
            arr = (arr.clamp(0, 1) * 255.0).to(torch.uint8)
        if arr.ndim == 3 and arr.shape[0] in (1, 3, 4):
            arr = arr.permute(1, 2, 0)
        np_img = arr.numpy()
    else:
        np_img = np.asarray(image)

    if np_img.ndim == 2:
        return cv2.cvtColor(np_img, cv2.COLOR_GRAY2RGB)
    if np_img.shape[-1] == 4:
        return cv2.cvtColor(np_img, cv2.COLOR_RGBA2RGB)
    return np.ascontiguousarray(np_img)


def tensor_to_bgr(image) -> np.ndarray:
    rgb = tensor_to_rgb(image)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def short_camera_name(camera_key: str) -> str:
    prefix = "observation.images."
    if camera_key.startswith(prefix):
        return camera_key[len(prefix) :]
    return camera_key.split(".")[-1]


def resolve_camera_keys(meta: LeRobotDatasetMetadata, camera_keys: list[str] | None) -> list[str]:
    available = list(meta.camera_keys)
    if not available:
        raise ValueError("Dataset has no camera keys for playback annotation")
    if camera_keys is None:
        return available
    if not camera_keys:
        return available
    for key in camera_keys:
        if key not in available:
            raise ValueError(f"camera key {key!r} not in dataset cameras: {available}")
    return list(camera_keys)


def episode_task_text(dataset: LeRobotDataset, episode_index: int) -> str:
    item = dataset[0]
    if "task" in item:
        return str(item["task"])
    tasks_col = dataset.meta.episodes["tasks"][episode_index]
    if isinstance(tasks_col, list) and tasks_col:
        first = tasks_col[0]
        if isinstance(first, str):
            return first
        if isinstance(first, dict):
            key = next(iter(first))
            return f"{key}: {first[key]}"
        return str(first)
    return ""


def load_frame_cameras(
    dataset: LeRobotDataset,
    frame_index: int,
    camera_keys: list[str],
) -> dict[str, np.ndarray]:
    max_frame = max(len(dataset) - 1, 0)
    frame_index = max(0, min(int(frame_index), max_frame))
    item = dataset[frame_index]
    return {key: tensor_to_rgb(item[key]) for key in camera_keys}


def _draw_label(image_rgb: np.ndarray, label: str) -> np.ndarray:
    out = image_rgb.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 28), (20, 20, 20), -1)
    cv2.putText(
        out,
        label,
        (8, 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (240, 240, 240),
        1,
        cv2.LINE_AA,
    )
    return out


def _fit_in_box(
    image_rgb: np.ndarray,
    box_w: int,
    box_h: int,
    *,
    fill: tuple[int, int, int] = (14, 18, 24),
) -> np.ndarray:
    """Scale ``image_rgb`` to fit inside ``box_w x box_h`` without stretching."""
    h, w = image_rgb.shape[:2]
    scale = min(box_w / max(w, 1), box_h / max(h, 1))
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    resized = cv2.resize(image_rgb, (new_w, new_h), interpolation=cv2.INTER_AREA)
    canvas = np.full((box_h, box_w, 3), fill, dtype=np.uint8)
    y0 = (box_h - new_h) // 2
    x0 = (box_w - new_w) // 2
    canvas[y0 : y0 + new_h, x0 : x0 + new_w] = resized
    return canvas


def _resize_to_height(image_rgb: np.ndarray, target_h: int) -> np.ndarray:
    h, w = image_rgb.shape[:2]
    if h == target_h:
        return image_rgb
    scale = target_h / h
    new_w = max(1, int(w * scale))
    return cv2.resize(image_rgb, (new_w, target_h), interpolation=cv2.INTER_AREA)


def _pad_to_width(image_rgb: np.ndarray, target_w: int, *, fill: tuple[int, int, int] = (14, 18, 24)) -> np.ndarray:
    """Pad horizontally to ``target_w`` without stretching."""
    h, w = image_rgb.shape[:2]
    if w >= target_w:
        return image_rgb
    pad_total = target_w - w
    left = pad_total // 2
    padded = np.full((h, target_w, 3), fill, dtype=image_rgb.dtype)
    padded[:, left : left + w] = image_rgb
    return padded


def _hstack_preserve_aspect(tiles: list[np.ndarray], *, gap: int = 4, fill: tuple[int, int, int] = (14, 18, 24)) -> np.ndarray:
    """Horizontally stack tiles; pad shorter ones to the tallest tile height."""
    if not tiles:
        raise ValueError("tiles must be non-empty")
    max_h = max(t.shape[0] for t in tiles)
    normalized: list[np.ndarray] = []
    for tile in tiles:
        if tile.shape[0] != max_h:
            tile = _pad_to_height(tile, max_h, fill=fill)
        normalized.append(tile)
    if gap <= 0:
        return np.hstack(normalized)
    spacer = np.full((max_h, gap, 3), fill, dtype=np.uint8)
    parts: list[np.ndarray] = []
    for idx, tile in enumerate(normalized):
        if idx > 0:
            parts.append(spacer)
        parts.append(tile)
    return np.hstack(parts)


def _pad_to_height(image_rgb: np.ndarray, target_h: int, *, fill: tuple[int, int, int] = (14, 18, 24)) -> np.ndarray:
    h, w = image_rgb.shape[:2]
    if h >= target_h:
        return image_rgb
    pad_total = target_h - h
    top = pad_total // 2
    padded = np.full((target_h, w, 3), fill, dtype=image_rgb.dtype)
    padded[top : top + h, :] = image_rgb
    return padded


def compose_camera_grid(
    camera_images: dict[str, np.ndarray],
    *,
    max_width: int = 1400,
    tile_height: int = 360,
) -> np.ndarray:
    """Arrange 1..N camera frames into a full-width labeled grid (RGB), preserving aspect ratio."""
    if not camera_images:
        raise ValueError("camera_images must be non-empty")

    fill = (14, 18, 24)
    gap = 6
    keys = list(camera_images.keys())
    n = len(keys)
    cols = 1 if n == 1 else 2 if n == 2 else 3
    rows = math.ceil(n / cols)
    cell_w = max(1, (max_width - gap * (cols - 1)) // cols)

    row_images: list[np.ndarray] = []
    for row in range(rows):
        row_keys = keys[row * cols : (row + 1) * cols]
        tiles: list[np.ndarray] = []
        for key in row_keys:
            fitted = _fit_in_box(camera_images[key], cell_w, tile_height, fill=fill)
            tiles.append(_draw_label(fitted, short_camera_name(key)))
        while len(tiles) < cols:
            tiles.append(np.full((tile_height, cell_w, 3), fill, dtype=np.uint8))

        if gap <= 0:
            row_images.append(np.hstack(tiles))
        else:
            spacer = np.full((tile_height, gap, 3), fill, dtype=np.uint8)
            parts: list[np.ndarray] = []
            for idx, tile in enumerate(tiles):
                if idx > 0:
                    parts.append(spacer)
                parts.append(tile)
            row_images.append(np.hstack(parts))

    grid = row_images[0] if len(row_images) == 1 else np.vstack(row_images)
    if grid.shape[1] < max_width:
        grid = _pad_to_width(grid, max_width, fill=fill)
    elif grid.shape[1] > max_width:
        scale = max_width / grid.shape[1]
        grid = cv2.resize(
            grid,
            (max_width, max(1, int(grid.shape[0] * scale))),
            interpolation=cv2.INTER_AREA,
        )
    return grid


def frame_from_timeline_click(
    click_x: int,
    image_width: int,
    episode_length: int,
    *,
    bar_y0: int,
    bar_y1: int,
    click_y: int,
) -> int | None:
    if click_y < bar_y0 or click_y > bar_y1 or image_width <= 0 or episode_length <= 0:
        return None
    ratio = min(max(click_x / image_width, 0.0), 1.0)
    return int(ratio * (episode_length - 1))
