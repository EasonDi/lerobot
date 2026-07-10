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

import json
from pathlib import Path

import pytest

from lerobot.data_processing.pi05_subtask_annotation.annotator_session import AnnotatorSession
from lerobot.data_processing.pi05_subtask_annotation.segment_io import (
    AnnotationStore,
    load_annotations,
    save_annotations,
)
from lerobot.data_processing.pi05_subtask_annotation.segments import (
    apply_subtask_at_frame,
    normalize_transitions,
    subtask_for_frame,
    transitions_to_segments,
    undo_last_transition,
)


def test_set_frame_clamps_out_of_range_index():
    session = AnnotatorSession.__new__(AnnotatorSession)
    session.episode_length = 552
    session.frame_index = 0
    session.set_frame(563)
    assert session.frame_index == 551


def test_normalize_transitions_inserts_frame_zero():
    transitions = [{"frame": 50, "subtask": "pick"}]
    normalized = normalize_transitions(transitions, episode_length=100, default_subtask="open")
    assert normalized[0].frame == 0
    assert normalized[0].subtask == "pick"
    assert normalized[1].frame == 50


def test_transitions_to_segments_covers_full_episode():
    transitions = [
        {"frame": 0, "subtask": "open"},
        {"frame": 40, "subtask": "pick"},
        {"frame": 80, "subtask": "place"},
    ]
    segments = transitions_to_segments(transitions, 100, default_subtask="open")
    assert [(s.start_frame, s.end_frame, s.name) for s in segments] == [
        (0, 40, "open"),
        (40, 80, "pick"),
        (80, 100, "place"),
    ]


def test_subtask_for_frame_lookup():
    segments = transitions_to_segments(
        [{"frame": 0, "subtask": "a"}, {"frame": 10, "subtask": "b"}],
        20,
        default_subtask="a",
    )
    assert subtask_for_frame(segments, 0) == "a"
    assert subtask_for_frame(segments, 15) == "b"
    assert subtask_for_frame(segments, 19) == "b"


def test_apply_subtask_replaces_future_transitions():
    transitions = [
        {"frame": 0, "subtask": "a"},
        {"frame": 20, "subtask": "b"},
        {"frame": 40, "subtask": "c"},
    ]
    updated = apply_subtask_at_frame(transitions, frame_index=25, subtask="x")
    assert updated == [{"frame": 0, "subtask": "a"}, {"frame": 20, "subtask": "b"}, {"frame": 25, "subtask": "x"}]


def test_undo_last_transition_keeps_minimum():
    transitions = [{"frame": 0, "subtask": "a"}, {"frame": 10, "subtask": "b"}]
    assert undo_last_transition(transitions) == [{"frame": 0, "subtask": "a"}]
    assert undo_last_transition([{"frame": 0, "subtask": "a"}]) == []


def test_annotation_store_roundtrip(tmp_path: Path):
    path = tmp_path / "subtask_segments.json"
    store = AnnotationStore.empty(["open", "pick"])
    store.set_episode_transitions(0, [{"frame": 0, "subtask": "open"}, {"frame": 5, "subtask": "pick"}])
    store.mark_completed(0)
    save_annotations(path, store)

    loaded = load_annotations(path)
    assert loaded.subtask_vocab == ["open", "pick"]
    assert loaded.get_episode_transitions(0)[1]["subtask"] == "pick"
    assert loaded.completed_episodes == [0]


def test_load_annotations_vocab_mismatch(tmp_path: Path):
    path = tmp_path / "subtask_segments.json"
    path.write_text(json.dumps({"subtask_vocab": ["a"], "episodes": {}, "completed_episodes": []}))
    with pytest.raises(ValueError, match="subtask_vocab mismatch"):
        load_annotations(path, subtask_vocab=["b"])


def test_can_go_previous_and_next():
    session = AnnotatorSession.__new__(AnnotatorSession)
    session.queue_pos = 1
    session.episode_indices = [0, 1, 2]
    assert session.can_go_previous
    assert session.can_go_next
    session.queue_pos = 0
    assert not session.can_go_previous
    session.queue_pos = 2
    assert not session.can_go_next


def test_compose_camera_grid_fills_max_width_for_three_cameras():
    import numpy as np

    from lerobot.data_processing.pi05_subtask_annotation.episode_loader import compose_camera_grid

    img = np.zeros((480, 640, 3), dtype=np.uint8)
    cameras = {f"observation.images.cam{i}": img for i in range(3)}
    grid = compose_camera_grid(cameras, max_width=1200, tile_height=360)
    assert grid.shape[1] == 1200
    assert grid.shape[0] == 360


def test_compose_camera_grid_supports_multiple_cameras():
    import numpy as np

    from lerobot.data_processing.pi05_subtask_annotation.episode_loader import compose_camera_grid

    img = np.zeros((120, 160, 3), dtype=np.uint8)
    for n in (1, 2, 3, 4):
        cameras = {f"observation.images.cam{i}": img for i in range(n)}
        grid = compose_camera_grid(cameras, max_width=640, tile_height=120)
        assert grid.ndim == 3
        assert grid.shape[2] == 3
        assert grid.shape[0] > 0 and grid.shape[1] > 0


def test_client_state_and_timeline_segments():
    from lerobot.data_processing.pi05_subtask_annotation.annotator_session import AnnotatorConfig

    session = AnnotatorSession.__new__(AnnotatorSession)
    session.cfg = AnnotatorConfig(
        repo_id="local/test",
        root=None,
        subtask_vocab=["open", "pick", "place"],
    )
    session.meta = type("Meta", (), {"total_episodes": 10})()
    session.store = AnnotationStore.empty(["open", "pick", "place"])
    session.annotations_path = Path("/tmp/subtask_segments.json")
    session.camera_keys = ["observation.images.top"]
    session.dataset_fps = 16.0
    session.episode_indices = [0, 1]
    session.queue_pos = 0
    session.ep_dataset = None
    session.current_episode = 0
    session.episode_length = 100
    session.frame_index = 25
    session.transitions = [{"frame": 0, "subtask": "open"}, {"frame": 40, "subtask": "pick"}]
    session.task_text = "pick and place"
    session.playing = False
    session.playback_speed = 1.5

    segments = session.timeline_segments_data()
    assert len(segments) == 2
    assert segments[0]["name"] == "open"
    assert segments[0]["start"] == 0
    assert segments[0]["end"] == 40
    assert "color" in segments[0]

    state = session.client_state()
    assert state["frame_index"] == 25
    assert state["current_subtask"] == "open"
    assert state["subtask_vocab"] == ["open", "pick", "place"]
    assert state["timeline_segments"] == segments


def test_fastapi_static_dir_exists():
    from lerobot.data_processing.pi05_subtask_annotation.fastapi_annotator import _static_dir

    static_dir = _static_dir()
    assert (static_dir / "index.html").is_file()
    assert (static_dir / "app.js").is_file()
    assert (static_dir / "styles.css").is_file()
