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

import numpy as np

from lerobot.data_processing.pi05_subtask_annotation.auto_left_annotate import (
    auto_transitions_from_left_arm,
)


def test_left_arm_four_subtasks_typical_cycle():
    vocab = ["s1", "s2", "s3", "s4"]
    gripper = np.array([255] * 80 + [0] * 160 + [255] * 60, dtype=np.float32)
    j6 = np.linspace(0, 100, len(gripper), dtype=np.float32)
    timestamps = np.arange(len(gripper), dtype=np.float64) / 16.0
    result = auto_transitions_from_left_arm(
        gripper=gripper,
        j6=j6,
        timestamps=timestamps,
        episode_length=len(gripper),
        subtask_vocab=vocab,
    )
    assert len(result.transitions) == 4
    frames = [t["frame"] for t in result.transitions]
    assert frames == sorted(frames)
    assert frames[0] == 0
    assert frames[-1] < len(gripper)


def test_left_arm_missing_gripper_events_flags_review():
    vocab = ["s1", "s2", "s3", "s4"]
    gripper = np.full(120, 120.0, dtype=np.float32)
    j6 = np.zeros(len(gripper), dtype=np.float32)
    timestamps = np.arange(len(gripper), dtype=np.float64) / 16.0
    result = auto_transitions_from_left_arm(
        gripper=gripper,
        j6=j6,
        timestamps=timestamps,
        episode_length=len(gripper),
        subtask_vocab=vocab,
    )
    assert result.needs_review
    assert "missing_open_C->O" in result.flags
    assert "missing_close_O->C" in result.flags
