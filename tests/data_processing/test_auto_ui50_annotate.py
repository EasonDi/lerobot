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

from lerobot.data_processing.pi05_subtask_annotation.auto_ui50_annotate import (
    GRIPPER_CLOSE,
    GRIPPER_OPEN,
    auto_transitions_from_ui50,
    debounced_ui50_events,
)


def test_debounced_events_open_close_cycle():
    gripper = np.array([255] * 5 + [0] * 80 + [200] * 40, dtype=np.float32)
    events = debounced_ui50_events(gripper)
    assert any(src == "C" and dst == "O" for _, src, dst in events)
    assert any(src == "O" and dst == "C" for _, src, dst in events)


def test_auto_transitions_three_subtasks():
    vocab = ["s1", "s2", "s3"]
    gripper = np.array([255] * 5 + [0] * 80 + [200] * 40, dtype=np.float32)
    result = auto_transitions_from_ui50(gripper, len(gripper), vocab)
    assert len(result.transitions) == 3
    assert result.transitions[0]["frame"] == 0
    assert result.transitions[1]["frame"] > 0
    assert result.transitions[2]["frame"] > result.transitions[1]["frame"]


def test_missing_close_flags_review():
    vocab = ["s1", "s2", "s3"]
    gripper = np.array([255] * 5 + [0] * 100, dtype=np.float32)
    result = auto_transitions_from_ui50(gripper, len(gripper), vocab)
    assert result.needs_review
    assert "missing_O->C" in result.flags
