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

import draccus

from lerobot.scripts.lerobot_annotate_subtask import AnnotateSubtaskConfig


def test_annotate_subtask_config_parsing():
    cfg = draccus.parse(
        AnnotateSubtaskConfig,
        args=[
            "--mode",
            "annotate",
            "--ui",
            "web",
            "--repo_id",
            "local/gyl",
            "--root",
            "/tmp/dataset",
            "--subtask_list",
            '["open", "pick"]',
            "--camera_keys",
            '["observation.images.top", "observation.images.left_wrist"]',
            "--playback_speed",
            "2.0",
            "--export_after_annotate",
            "true",
        ],
    )
    assert cfg.mode == "annotate"
    assert cfg.ui == "web"
    assert cfg.subtask_list == ["open", "pick"]
    assert cfg.resolved_camera_keys() == [
        "observation.images.top",
        "observation.images.left_wrist",
    ]
    assert cfg.playback_speed == 2.0
    assert cfg.export_after_annotate is True
