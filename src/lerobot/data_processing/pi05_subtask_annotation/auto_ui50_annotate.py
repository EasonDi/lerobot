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

"""Auto-annotate PI05 subtasks from action.right_ui50 gripper commands."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq

from .segment_io import AnnotationStore, load_annotations, save_annotations

logger = logging.getLogger(__name__)

GRIPPER_OPEN = 50
GRIPPER_CLOSE = 150
DEBOUNCE_FRAMES = 3
OFFSET_S2_AFTER_OPEN = 9
OFFSET_S3_AFTER_CLOSE = 10
FALLBACK_S3_RATIO = 0.84


@dataclass
class AutoAnnotateResult:
    episode_index: int
    transitions: list[dict[str, int | str]]
    events: list[tuple[int, str, str]]
    flags: list[str] = field(default_factory=list)

    @property
    def needs_review(self) -> bool:
        return bool(self.flags)


def _action_ui50_index(info: dict[str, Any]) -> int:
    return info["features"]["action"]["names"].index("right_ui50")


def _load_parquet_frames(root: Path) -> tuple[Any, dict[str, Any]]:
    info = json.loads((root / "meta/info.json").read_text(encoding="utf-8"))
    df = pq.read_table(root / "data/chunk-000/file-000.parquet").to_pandas()
    return df, info


def _episode_lengths(root: Path, total_episodes: int) -> dict[int, int]:
    ep_path = root / "meta/episodes/chunk-000/file-000.parquet"
    if not ep_path.is_file():
        return {}
    ep_meta = pq.read_table(ep_path).to_pandas()
    return {int(ep_meta["episode_index"][i]): int(ep_meta["length"][i]) for i in range(len(ep_meta))}


def debounced_ui50_events(gripper: np.ndarray) -> list[tuple[int, str, str]]:
    """Return debounced (frame, from_state, to_state) gripper command transitions."""
    if len(gripper) == 0:
        return []

    state: str | None = "C" if gripper[0] >= GRIPPER_CLOSE else ("O" if gripper[0] <= GRIPPER_OPEN else None)
    events: list[tuple[int, str, str]] = []
    candidate: str | None = None
    count = 0

    for index, value in enumerate(gripper):
        raw = "O" if value <= GRIPPER_OPEN else ("C" if value >= GRIPPER_CLOSE else None)
        if raw is None:
            continue
        if state is not None and raw == state:
            candidate, count = None, 0
            continue
        if raw == candidate:
            count += 1
        else:
            candidate, count = raw, 1
        if count >= DEBOUNCE_FRAMES:
            frame = index - DEBOUNCE_FRAMES + 1
            if state is not None and candidate != state:
                events.append((frame, state, candidate))
            state = candidate
            candidate, count = None, 0
    return events


def auto_transitions_from_ui50(
    gripper: np.ndarray,
    episode_length: int,
    subtask_vocab: list[str],
) -> AutoAnnotateResult:
    if len(subtask_vocab) < 3:
        raise ValueError("auto ui50 annotator expects at least 3 subtasks")

    events = debounced_ui50_events(gripper)
    open_frame = next((frame for frame, src, dst in events if src == "C" and dst == "O"), None)
    close_frame = next((frame for frame, src, dst in events if src == "O" and dst == "C"), None)

    flags: list[str] = []
    if open_frame is None:
        flags.append("missing_C->O")
    if close_frame is None:
        flags.append("missing_O->C")
    if open_frame is not None and close_frame is not None and close_frame <= open_frame:
        flags.append("O->C_before_C->O")

    open_count = sum(1 for _, src, dst in events if src == "C" and dst == "O")
    close_count = sum(1 for _, src, dst in events if src == "O" and dst == "C")
    if open_count > 1:
        flags.append(f"multiple_C->O({open_count})")
    if close_count > 1:
        flags.append(f"multiple_O->C({close_count})")
    if len(events) > 4:
        flags.append(f"many_transitions({len(events)})")

    ep_len = max(int(episode_length), 1)
    if open_frame is not None and close_frame is not None and close_frame > open_frame:
        s2 = min(open_frame + OFFSET_S2_AFTER_OPEN, ep_len - 2)
        s3 = min(close_frame + OFFSET_S3_AFTER_CLOSE, ep_len - 1)
    elif open_frame is not None:
        s2 = min(open_frame + OFFSET_S2_AFTER_OPEN, ep_len - 2)
        s3 = min(int(ep_len * FALLBACK_S3_RATIO), ep_len - 1)
        flags.append("fallback_s3_no_close")
    elif close_frame is not None:
        s2 = min(max(1, close_frame // 2), ep_len - 2)
        s3 = min(close_frame + OFFSET_S3_AFTER_CLOSE, ep_len - 1)
        flags.append("fallback_s2_no_open")
    else:
        s2 = min(int(ep_len * 0.35), ep_len - 2)
        s3 = min(int(ep_len * FALLBACK_S3_RATIO), ep_len - 1)
        flags.append("fallback_both_missing")

    if s2 >= s3:
        flags.append("s2>=s3")
        s3 = min(s2 + max(5, ep_len // 10), ep_len - 1)
    if s3 >= ep_len - 1:
        flags.append("s3_too_late")
    if s3 - s2 < 5:
        flags.append("s3_segment_too_short")

    transitions = [
        {"frame": 0, "subtask": subtask_vocab[0]},
        {"frame": int(s2), "subtask": subtask_vocab[1]},
        {"frame": int(s3), "subtask": subtask_vocab[2]},
    ]
    return AutoAnnotateResult(
        episode_index=-1,
        transitions=transitions,
        events=events,
        flags=flags,
    )


def fill_annotations_from_ui50(
    *,
    dataset_root: Path | str,
    annotations_path: Path | str | None = None,
    preserve_episodes: set[int] | None = None,
    mark_auto_completed: bool = True,
) -> tuple[AnnotationStore, list[AutoAnnotateResult]]:
    """Fill missing episode transitions using action.right_ui50 thresholds."""
    root = Path(dataset_root)
    path = Path(annotations_path) if annotations_path is not None else root / "annotations" / "subtask_segments.json"
    store = load_annotations(path)
    preserve = preserve_episodes if preserve_episodes is not None else set(store.completed_episodes)

    df, info = _load_parquet_frames(root)
    ui50_idx = _action_ui50_index(info)
    total_eps = int(info["total_episodes"])
    lengths = _episode_lengths(root, total_eps)

    review_results: list[AutoAnnotateResult] = []

    for ep in range(total_eps):
        if ep in preserve and store.get_episode_transitions(ep):
            continue

        sub = df[df["episode_index"] == ep].sort_values("frame_index")
        ep_len = lengths.get(ep, len(sub))
        if ep_len <= 0 or len(sub) == 0:
            continue

        gripper = np.array([row[ui50_idx] for row in sub["action"]])
        result = auto_transitions_from_ui50(gripper, ep_len, store.subtask_vocab)
        result.episode_index = ep
        store.set_episode_transitions(ep, result.transitions)

        if result.needs_review:
            review_results.append(result)
        elif mark_auto_completed and not store.is_completed(ep):
            store.mark_completed(ep)

    save_annotations(path, store)

    review_path = path.parent / "review_episodes_ui50.json"
    review_payload = {
        "thresholds": {
            "open": GRIPPER_OPEN,
            "close": GRIPPER_CLOSE,
            "debounce_frames": DEBOUNCE_FRAMES,
            "offset_s2_after_open": OFFSET_S2_AFTER_OPEN,
            "offset_s3_after_close": OFFSET_S3_AFTER_CLOSE,
        },
        "episodes": [
            {
                "episode_index": r.episode_index,
                "flags": r.flags,
                "events": [{"frame": f, "from": a, "to": b} for f, a, b in r.events],
                "transitions": r.transitions,
            }
            for r in sorted(review_results, key=lambda x: x.episode_index)
        ],
    }
    review_path.write_text(json.dumps(review_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    logger.info(
        "Auto-filled ui50 annotations: %d episodes reviewed, saved to %s",
        len(review_results),
        review_path,
    )
    return store, review_results
