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

"""Transition / segment helpers for PI05 subtask annotation."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SubtaskTransition:
    frame: int
    subtask: str


@dataclass(frozen=True)
class SubtaskSegment:
    name: str
    start_frame: int
    end_frame: int


def normalize_transitions(
    transitions: list[dict[str, int | str]],
    *,
    episode_length: int,
    default_subtask: str,
) -> list[SubtaskTransition]:
    """Sort, dedupe, and ensure coverage from frame 0."""
    if episode_length <= 0:
        raise ValueError(f"episode_length must be positive, got {episode_length}")

    parsed: list[SubtaskTransition] = []
    for item in transitions:
        frame = int(item["frame"])
        subtask = str(item["subtask"]).strip()
        if not subtask:
            raise ValueError("subtask text must be non-empty")
        if frame < 0 or frame >= episode_length:
            raise ValueError(f"transition frame {frame} out of range [0, {episode_length})")
        parsed.append(SubtaskTransition(frame=frame, subtask=subtask))

    if not parsed:
        parsed = [SubtaskTransition(frame=0, subtask=default_subtask)]
    elif parsed[0].frame != 0:
        parsed.insert(0, SubtaskTransition(frame=0, subtask=parsed[0].subtask))

    parsed.sort(key=lambda t: t.frame)
    deduped: list[SubtaskTransition] = []
    for transition in parsed:
        if deduped and deduped[-1].frame == transition.frame:
            deduped[-1] = transition
        else:
            deduped.append(transition)
    return deduped


def transitions_to_segments(
    transitions: list[dict[str, int | str]] | list[SubtaskTransition],
    episode_length: int,
    *,
    default_subtask: str,
) -> list[SubtaskSegment]:
    """Expand sorted transitions into contiguous [start, end) segments."""
    if not transitions:
        return [SubtaskSegment(name=default_subtask, start_frame=0, end_frame=episode_length)]

    if isinstance(transitions[0], SubtaskTransition):
        normalized = list(transitions)  # type: ignore[arg-type]
    else:
        normalized = normalize_transitions(
            transitions,  # type: ignore[arg-type]
            episode_length=episode_length,
            default_subtask=default_subtask,
        )

    segments: list[SubtaskSegment] = []
    for idx, transition in enumerate(normalized):
        start = transition.frame
        end = normalized[idx + 1].frame if idx + 1 < len(normalized) else episode_length
        if end <= start:
            raise ValueError(f"invalid segment bounds [{start}, {end}) for subtask {transition.subtask!r}")
        segments.append(SubtaskSegment(name=transition.subtask, start_frame=start, end_frame=end))
    return segments


def subtask_for_frame(segments: list[SubtaskSegment], frame_index: int) -> str:
    """Return the subtask label for a frame index inside one episode."""
    for segment in segments:
        if segment.start_frame <= frame_index < segment.end_frame:
            return segment.name
    if segments:
        return segments[-1].name
    raise ValueError("segments must be non-empty")


def apply_subtask_at_frame(
    transitions: list[dict[str, int | str]],
    *,
    frame_index: int,
    subtask: str,
) -> list[dict[str, int | str]]:
    """Insert or replace a transition at ``frame_index`` and drop later ones."""
    kept = [t for t in transitions if int(t["frame"]) < frame_index]
    kept.append({"frame": frame_index, "subtask": subtask})
    kept.sort(key=lambda t: int(t["frame"]))
    return kept


def undo_last_transition(transitions: list[dict[str, int | str]]) -> list[dict[str, int | str]]:
    """Remove the latest transition while keeping frame 0 if possible."""
    if len(transitions) <= 1:
        return []
    sorted_transitions = sorted(transitions, key=lambda t: int(t["frame"]))
    return sorted_transitions[:-1]
