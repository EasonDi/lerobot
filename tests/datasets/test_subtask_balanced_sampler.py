#!/usr/bin/env python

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

from __future__ import annotations

import pytest

from lerobot.datasets.sampler import EpisodeAwareWeightedSampler, compute_balanced_frame_weights


class _FakeRow(dict):
    pass


class _FakeHFDataset:
    column_names = ["subtask", "task_index"]

    def __init__(self, rows: list[dict]):
        self._rows = rows

    def __getitem__(self, idx: int):
        return self._rows[idx]


def test_compute_balanced_frame_weights_subtask():
    hf_dataset = _FakeHFDataset(
        [
        {"subtask": "a", "task_index": 0},
        {"subtask": "a", "task_index": 0},
        {"subtask": "b", "task_index": 1},
    ]
    )
    weights = compute_balanced_frame_weights(
        hf_dataset,
        [0, 1, 2],
        balance_subtask=True,
        balance_task=False,
    )
    assert weights[2] > weights[0]
    assert weights[2] > weights[1]


def test_compute_balanced_frame_weights_task():
    hf_dataset = _FakeHFDataset(
        [
        {"subtask": "a", "task_index": 0},
        {"subtask": "b", "task_index": 0},
        {"subtask": "c", "task_index": 1},
        {"subtask": "d", "task_index": 1},
        {"subtask": "e", "task_index": 1},
    ]
    )
    weights = compute_balanced_frame_weights(
        hf_dataset,
        [0, 1, 2, 3, 4],
        balance_subtask=False,
        balance_task=True,
    )
    assert weights[0] > weights[2]
    assert weights[1] > weights[4]


def test_episode_aware_weighted_sampler_yields_indices():
    sampler = EpisodeAwareWeightedSampler([10, 11, 12], [1.0, 2.0, 1.0], shuffle=True, num_samples=6, seed=0)
    samples = list(sampler)
    assert len(samples) == 6
    assert all(sample in {10, 11, 12} for sample in samples)


def test_episode_aware_weighted_sampler_resume_is_sample_exact():
    reference = EpisodeAwareWeightedSampler([10, 11, 12, 13], [1.0, 2.0, 1.0, 3.0], shuffle=True, seed=7)
    full = list(reference)
    assert len(full) == 4

    resumed = EpisodeAwareWeightedSampler([10, 11, 12, 13], [1.0, 2.0, 1.0, 3.0], shuffle=True, seed=7)
    resumed.load_state_dict({"epoch": 0, "start_index": 2})
    assert list(resumed) == full[2:]


def test_compute_balanced_frame_weights_requires_subtask_column():
    hf_dataset = _FakeHFDataset([{"task_index": 0}])
    hf_dataset.column_names = ["task_index"]
    with pytest.raises(ValueError, match="subtask"):
        compute_balanced_frame_weights(hf_dataset, [0], balance_subtask=True)
