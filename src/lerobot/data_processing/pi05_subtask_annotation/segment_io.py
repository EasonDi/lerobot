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

"""JSON persistence for PI05 subtask annotations."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class AnnotationStore:
    subtask_vocab: list[str]
    episodes: dict[str, dict[str, Any]] = field(default_factory=dict)
    completed_episodes: list[int] = field(default_factory=list)
    skipped_episodes: list[int] = field(default_factory=list)

    @classmethod
    def empty(cls, subtask_vocab: list[str]) -> AnnotationStore:
        if not subtask_vocab:
            raise ValueError("subtask_vocab must be non-empty")
        return cls(subtask_vocab=list(subtask_vocab))

    def get_episode_transitions(self, episode_index: int) -> list[dict[str, int | str]]:
        payload = self.episodes.get(str(episode_index), {})
        transitions = payload.get("transitions", [])
        if not isinstance(transitions, list):
            return []
        return [{"frame": int(t["frame"]), "subtask": str(t["subtask"])} for t in transitions]

    def set_episode_transitions(self, episode_index: int, transitions: list[dict[str, int | str]]) -> None:
        self.episodes[str(episode_index)] = {
            "transitions": [{"frame": int(t["frame"]), "subtask": str(t["subtask"])} for t in transitions]
        }

    def mark_completed(self, episode_index: int) -> None:
        if episode_index not in self.completed_episodes:
            self.completed_episodes.append(episode_index)
        self.completed_episodes.sort()
        if episode_index in self.skipped_episodes:
            self.skipped_episodes.remove(episode_index)

    def mark_skipped(self, episode_index: int) -> None:
        if episode_index not in self.skipped_episodes:
            self.skipped_episodes.append(episode_index)
        self.skipped_episodes.sort()

    def is_completed(self, episode_index: int) -> bool:
        return episode_index in self.completed_episodes

    def to_dict(self) -> dict[str, Any]:
        return {
            "subtask_vocab": self.subtask_vocab,
            "episodes": self.episodes,
            "completed_episodes": self.completed_episodes,
            "skipped_episodes": self.skipped_episodes,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> AnnotationStore:
        vocab = raw.get("subtask_vocab")
        if not isinstance(vocab, list) or not all(isinstance(v, str) for v in vocab):
            raise ValueError("annotations file must contain a string list 'subtask_vocab'")
        completed = raw.get("completed_episodes", [])
        skipped = raw.get("skipped_episodes", [])
        episodes = raw.get("episodes", {})
        if not isinstance(episodes, dict):
            raise ValueError("'episodes' must be a dict")
        store = cls(
            subtask_vocab=list(vocab),
            episodes=episodes,
            completed_episodes=[int(x) for x in completed] if isinstance(completed, list) else [],
            skipped_episodes=[int(x) for x in skipped] if isinstance(skipped, list) else [],
        )
        return store


def default_annotations_path(dataset_root: Path) -> Path:
    return dataset_root / "annotations" / "subtask_segments.json"


def load_annotations(path: Path, subtask_vocab: list[str] | None = None) -> AnnotationStore:
    if not path.is_file():
        if subtask_vocab is None:
            raise FileNotFoundError(f"annotations file not found: {path}")
        return AnnotationStore.empty(subtask_vocab)
    with path.open(encoding="utf-8") as file:
        raw = json.load(file)
    store = AnnotationStore.from_dict(raw)
    if subtask_vocab is not None and store.subtask_vocab != subtask_vocab:
        raise ValueError(
            f"subtask_vocab mismatch: file has {store.subtask_vocab!r}, config has {subtask_vocab!r}"
        )
    return store


def save_annotations(path: Path, store: AnnotationStore) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(store.to_dict(), file, indent=2, ensure_ascii=False)
        file.write("\n")
