#!/usr/bin/env python

# Copyright 2024 The HuggingFace Inc. team. All rights reserved.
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
import logging
from collections import Counter
from collections.abc import Iterator

import torch

logger = logging.getLogger(__name__)


class EpisodeAwareSampler:
    def __init__(
        self,
        dataset_from_indices: list[int],
        dataset_to_indices: list[int],
        episode_indices_to_use: list | None = None,
        drop_n_first_frames: int = 0,
        drop_n_last_frames: int = 0,
        shuffle: bool = False,
    ):
        """Sampler that optionally incorporates episode boundary information.

        Args:
            dataset_from_indices: List of indices containing the start of each episode in the dataset.
            dataset_to_indices: List of indices containing the end of each episode in the dataset.
            episode_indices_to_use: List of episode indices to use. If None, all episodes are used.
                                    Assumes that episodes are indexed from 0 to N-1.
            drop_n_first_frames: Number of frames to drop from the start of each episode.
            drop_n_last_frames: Number of frames to drop from the end of each episode.
            shuffle: Whether to shuffle the indices.
        """
        if drop_n_first_frames < 0:
            raise ValueError(f"drop_n_first_frames must be >= 0, got {drop_n_first_frames}")
        if drop_n_last_frames < 0:
            raise ValueError(f"drop_n_last_frames must be >= 0, got {drop_n_last_frames}")

        indices = []
        for episode_idx, (start_index, end_index) in enumerate(
            zip(dataset_from_indices, dataset_to_indices, strict=True)
        ):
            if episode_indices_to_use is None or episode_idx in episode_indices_to_use:
                ep_length = end_index - start_index
                if drop_n_first_frames + drop_n_last_frames >= ep_length:
                    logger.warning(
                        "Episode %d has %d frames but drop_n_first_frames=%d and "
                        "drop_n_last_frames=%d removes all frames. Skipping.",
                        episode_idx,
                        ep_length,
                        drop_n_first_frames,
                        drop_n_last_frames,
                    )
                    continue
                indices.extend(range(start_index + drop_n_first_frames, end_index - drop_n_last_frames))

        if not indices:
            raise ValueError(
                "No valid frames remain after applying drop_n_first_frames and drop_n_last_frames. "
                "All episodes were either filtered out or had too few frames."
            )

        self.indices = indices
        self.shuffle = shuffle

    def __iter__(self) -> Iterator[int]:
        if self.shuffle:
            for i in torch.randperm(len(self.indices)):
                yield self.indices[i]
        else:
            for i in self.indices:
                yield i

    def __len__(self) -> int:
        return len(self.indices)


class EpisodeAwareWeightedSampler:
    """Episode-filtered sampler with optional inverse-frequency frame weights."""

    def __init__(
        self,
        indices: list[int],
        weights: list[float],
        *,
        shuffle: bool = True,
        num_samples: int | None = None,
    ):
        if len(indices) != len(weights):
            raise ValueError(
                f"indices and weights must have the same length, got {len(indices)} and {len(weights)}"
            )
        if not indices:
            raise ValueError("EpisodeAwareWeightedSampler requires at least one frame index.")
        self.indices = indices
        self.weights = torch.as_tensor(weights, dtype=torch.double)
        self.shuffle = shuffle
        self.num_samples = num_samples if num_samples is not None else len(indices)

    def __iter__(self) -> Iterator[int]:
        if self.shuffle:
            weighted = torch.utils.data.WeightedRandomSampler(
                weights=self.weights,
                num_samples=self.num_samples,
                replacement=True,
            )
            for position in weighted:
                yield self.indices[int(position)]
            return
        for idx in self.indices:
            yield idx

    def __len__(self) -> int:
        return self.num_samples


def compute_balanced_frame_weights(
    hf_dataset,
    frame_indices: list[int],
    *,
    balance_subtask: bool = False,
    balance_task: bool = False,
    subtask_key: str = "subtask",
) -> list[float]:
    """Compute per-frame weights for inverse-frequency balancing."""
    if not balance_subtask and not balance_task:
        return [1.0] * len(frame_indices)

    column_names = set(hf_dataset.column_names)
    weights = [1.0] * len(frame_indices)

    if balance_subtask:
        if subtask_key not in column_names:
            raise ValueError(
                f"balance_subtask_sampling=True requires '{subtask_key}' in the dataset, "
                f"available columns: {sorted(column_names)}"
            )
        subtask_counts: Counter[str] = Counter()
        frame_subtasks: list[str] = []
        for frame_idx in frame_indices:
            value = hf_dataset[int(frame_idx)][subtask_key]
            if isinstance(value, torch.Tensor):
                value = value.item() if value.numel() == 1 else str(value[0].item())
            subtask = str(value)
            frame_subtasks.append(subtask)
            subtask_counts[subtask] += 1
        for i, subtask in enumerate(frame_subtasks):
            weights[i] *= 1.0 / subtask_counts[subtask]

    if balance_task:
        if "task_index" not in column_names:
            raise ValueError(
                "balance_task_sampling=True requires 'task_index' in the dataset, "
                f"available columns: {sorted(column_names)}"
            )
        task_counts: Counter[int] = Counter()
        frame_tasks: list[int] = []
        for frame_idx in frame_indices:
            value = hf_dataset[int(frame_idx)]["task_index"]
            task_idx = int(value.item()) if isinstance(value, torch.Tensor) else int(value)
            frame_tasks.append(task_idx)
            task_counts[task_idx] += 1
        for i, task_idx in enumerate(frame_tasks):
            weights[i] *= 1.0 / task_counts[task_idx]

    total = float(sum(weights))
    if total <= 0.0:
        return [1.0] * len(frame_indices)
    scale = len(weights) / total
    return [weight * scale for weight in weights]
