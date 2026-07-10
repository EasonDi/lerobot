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

"""Export annotated subtasks into a new LeRobot dataset."""

from __future__ import annotations

import logging
from pathlib import Path

from lerobot.datasets import LeRobotDataset, add_features
from lerobot.datasets.feature_utils import subtask_column_feature
from lerobot.policies.pi05.subtask_config_utils import write_subtask_vocab_to_dataset
from lerobot.utils.constants import HF_LEROBOT_HOME, SUBTASK

from .segment_io import AnnotationStore, load_annotations
from .segments import transitions_to_segments

logger = logging.getLogger(__name__)


def _episode_lengths(dataset: LeRobotDataset) -> dict[int, int]:
    lengths: dict[int, int] = {}
    episodes = dataset.meta.episodes
    for ep_idx in range(dataset.meta.total_episodes):
        lengths[ep_idx] = int(episodes["length"][ep_idx])
    return lengths


def _build_subtask_lookup(store: AnnotationStore, episode_lengths: dict[int, int]):
    segments_by_episode: dict[int, list] = {}
    default_subtask = store.subtask_vocab[0]
    for ep_idx, length in episode_lengths.items():
        transitions = store.get_episode_transitions(ep_idx)
        if not transitions:
            transitions = [{"frame": 0, "subtask": default_subtask}]
        segments_by_episode[ep_idx] = transitions_to_segments(
            transitions,
            length,
            default_subtask=default_subtask,
        )

    def lookup(row: dict, episode_index: int, frame_index: int) -> str:
        segments = segments_by_episode.get(int(episode_index))
        if segments is None:
            return default_subtask
        for segment in segments:
            if segment.start_frame <= int(frame_index) < segment.end_frame:
                return segment.name
        return segments[-1].name

    return lookup


def export_annotated_dataset(
    *,
    repo_id: str,
    root: Path | str | None,
    annotations_path: Path,
    output_repo_id: str | None = None,
    output_root: Path | str | None = None,
    push_to_hub: bool = False,
) -> LeRobotDataset:
    dataset = LeRobotDataset(repo_id, root=root)
    if SUBTASK in dataset.meta.features:
        raise ValueError(
            f"Dataset already has a '{SUBTASK}' feature. Export to a new dataset id/path instead."
        )

    store = load_annotations(annotations_path)
    if not store.completed_episodes and not store.episodes:
        raise ValueError("No annotations found. Run annotate mode first.")

    incomplete = [
        ep
        for ep in range(dataset.meta.total_episodes)
        if ep not in store.completed_episodes and not store.get_episode_transitions(ep)
    ]
    if incomplete:
        logger.warning(
            "%d/%d episodes have no saved annotations; exporting them with subtask_vocab[0] for all frames.",
            len(incomplete),
            dataset.meta.total_episodes,
        )

    missing = [
        ep
        for ep in store.completed_episodes
        if not store.get_episode_transitions(ep)
    ]
    if missing:
        raise ValueError(f"Completed episodes missing transitions: {missing[:10]}")

    episode_lengths = _episode_lengths(dataset)
    lookup = _build_subtask_lookup(store, episode_lengths)

    out_repo_id = output_repo_id or f"{repo_id}_subtask"
    out_root = Path(output_root) if output_root is not None else HF_LEROBOT_HOME / out_repo_id

    logger.info("Exporting subtask column to %s", out_root)
    new_dataset = add_features(
        dataset,
        features={
            SUBTASK: (lookup, subtask_column_feature()),
        },
        repo_id=out_repo_id,
        output_dir=out_root,
    )
    write_subtask_vocab_to_dataset(new_dataset.root, store.subtask_vocab)
    if push_to_hub:
        new_dataset.push_to_hub()
    return new_dataset
