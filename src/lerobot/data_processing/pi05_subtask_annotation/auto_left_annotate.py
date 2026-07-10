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

"""Auto-annotate left-arm PI05 subtasks (4 stages) from gripper + wrist rotation signals."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pyarrow.parquet as pq

from lerobot.datasets.video_utils import decode_video_frames

from .auto_ui50_annotate import GRIPPER_CLOSE, GRIPPER_OPEN, debounced_ui50_events
from .segment_io import AnnotationStore, load_annotations, save_annotations

logger = logging.getLogger(__name__)

LEFT_UI50_KEY = "left_ui50"
LEFT_J6_KEY = "left_j6.pos"
LEFT_J1_KEY = "left_j1.pos"
LEFT_J2_KEY = "left_j2.pos"
LEFT_J3_KEY = "left_j3.pos"
TOP_CAMERA_KEY = "observation.images.top"

GRIPPER_SETTLE_FRAMES = 3
ROTATION_GATE_DEG = 45.0
ROTATION_TARGET_DEG = 70.0
POST_LIFT_ROT_DEG = 12.0
LIFT_J_DELTA = 3.0
LIFT_OFFSET = 3
SUSTAINED_LIFT_FRAMES = 3
J6_STILL_ROTATING_WINDOW = 12
J6_STILL_ROTATING_DEG = 9.0
MIN_SEGMENT_FRAMES = 5
VISUAL_WINDOW = 10
VISUAL_CAMERA = TOP_CAMERA_KEY


@dataclass
class LeftAutoAnnotateResult:
    episode_index: int
    transitions: list[dict[str, int | str]]
    events: list[tuple[int, str, str]]
    flags: list[str] = field(default_factory=list)
    boundary_frames: dict[str, int | None] = field(default_factory=dict)

    @property
    def needs_review(self) -> bool:
        return bool(self.flags)


def _action_left_ui50_index(info: dict[str, Any]) -> int:
    return info["features"]["action"]["names"].index(LEFT_UI50_KEY)


def _state_left_j6_index(info: dict[str, Any]) -> int:
    return info["features"]["observation.state"]["names"].index(LEFT_J6_KEY)


def _state_left_j1_index(info: dict[str, Any]) -> int:
    return info["features"]["observation.state"]["names"].index(LEFT_J1_KEY)


def _state_left_j2_index(info: dict[str, Any]) -> int:
    return info["features"]["observation.state"]["names"].index(LEFT_J2_KEY)


def _state_left_j3_index(info: dict[str, Any]) -> int:
    return info["features"]["observation.state"]["names"].index(LEFT_J3_KEY)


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


def _gripper_is_open(value: float) -> bool:
    return value <= GRIPPER_OPEN


def _gripper_is_close(value: float) -> bool:
    return value >= GRIPPER_CLOSE


def _find_first_event_frame(events: list[tuple[int, str, str]], src: str, dst: str) -> int | None:
    return next((frame for frame, event_src, event_dst in events if event_src == src and event_dst == dst), None)


def _find_last_event_frame(events: list[tuple[int, str, str]], src: str, dst: str) -> int | None:
    frames = [frame for frame, event_src, event_dst in events if event_src == src and event_dst == dst]
    return frames[-1] if frames else None


def _count_events(events: list[tuple[int, str, str]], src: str, dst: str) -> int:
    return sum(1 for _, event_src, event_dst in events if event_src == src and event_dst == dst)


def _settled_gripper_frame(
    gripper: np.ndarray,
    raw_frame: int,
    *,
    direction: Literal["open", "close"],
    max_shift: int = 12,
) -> int:
    """Nudge boundary to the first locally stable gripper frame after the transition."""
    start = max(0, raw_frame)
    end = min(len(gripper), start + max_shift + 1)
    if start >= len(gripper):
        return start

    predicate = _gripper_is_open if direction == "open" else _gripper_is_close
    for frame in range(start, end):
        tail = gripper[frame : min(len(gripper), frame + GRIPPER_SETTLE_FRAMES)]
        if len(tail) < GRIPPER_SETTLE_FRAMES:
            continue
        if all(predicate(value) for value in tail):
            return frame
    return start


def _joint_lift_delta(j1: np.ndarray, j2: np.ndarray, j3: np.ndarray, frame: int, open_frame: int) -> float:
    return max(
        float(j1[frame]) - float(j1[open_frame]),
        float(j2[frame]) - float(j2[open_frame]),
        float(j3[frame]) - float(j3[open_frame]),
    )


def _first_sustained_lift_frame(
    j1: np.ndarray,
    j2: np.ndarray,
    j3: np.ndarray,
    start: int,
    end: int,
    open_frame: int,
) -> int | None:
    last_start = end - SUSTAINED_LIFT_FRAMES + 1
    for frame in range(start, last_start + 1):
        if all(
            _joint_lift_delta(j1, j2, j3, frame + offset, open_frame) > LIFT_J_DELTA
            for offset in range(SUSTAINED_LIFT_FRAMES)
        ):
            return frame
    return None


def _j6_still_rotating(j6: np.ndarray, rot_done: int, search_end: int) -> bool:
    end = min(search_end, rot_done + J6_STILL_ROTATING_WINDOW)
    return float(j6[end]) - float(j6[rot_done]) > J6_STILL_ROTATING_DEG


def _rotation_complete_frame(
    j6: np.ndarray,
    open_frame: int,
    episode_length: int,
    *,
    close_frame: int | None = None,
    j1: np.ndarray | None = None,
    j2: np.ndarray | None = None,
    j3: np.ndarray | None = None,
) -> tuple[int, list[str]]:
    """Detect rotate->lift boundary.

    When early lift appears before rotation truly finishes, ignore it and wait for
    sustained lift after j6 stops turning. Otherwise use the first sustained lift
    after the rotation target, falling back to rot_done.
    """
    flags: list[str] = []
    if open_frame < 0 or open_frame >= len(j6):
        flags.append("invalid_open_frame_for_rotation")
        return min(max(1, episode_length // 3), episode_length - 2), flags

    search_end = min(len(j6) - 1, close_frame if close_frame is not None else episode_length - 1)
    j6_base = float(j6[open_frame])

    if j1 is None or j2 is None or j3 is None:
        flags.append("missing_lift_joints")
        hit = next(
            (
                frame
                for frame in range(open_frame + 1, search_end + 1)
                if float(j6[frame]) >= j6_base + ROTATION_TARGET_DEG
            ),
            None,
        )
        return int(hit if hit is not None else open_frame + MIN_SEGMENT_FRAMES), flags

    gate_frame = next(
        (
            frame
            for frame in range(open_frame + 1, search_end + 1)
            if float(j6[frame]) >= j6_base + ROTATION_GATE_DEG
        ),
        None,
    )
    rot_done = next(
        (
            frame
            for frame in range(open_frame + 1, search_end + 1)
            if float(j6[frame]) >= j6_base + ROTATION_TARGET_DEG
        ),
        None,
    )
    if rot_done is None:
        rot_done = int(open_frame + np.argmax(j6[open_frame : search_end + 1]))
        flags.append("rotation_target_not_reached")

    lift_any = next(
        (
            frame
            for frame in range(open_frame + 1, search_end + 1)
            if _joint_lift_delta(j1, j2, j3, frame, open_frame) > LIFT_J_DELTA
        ),
        None,
    )
    sustained_lift = _first_sustained_lift_frame(j1, j2, j3, rot_done, search_end + 1, open_frame)

    early_lift = lift_any is not None and lift_any < rot_done
    still_rotating = _j6_still_rotating(j6, rot_done, search_end)

    if early_lift and not still_rotating:
        rot_frame = rot_done
        flags.append("early_lift_rotation_done")
    elif early_lift and still_rotating and sustained_lift is not None:
        rot_frame = sustained_lift - LIFT_OFFSET
        if gate_frame is not None and lift_any is not None and lift_any >= gate_frame:
            flags.append("lift_during_rotate_wait_sustained")
        else:
            flags.append("early_lift_wait_sustained")
    elif sustained_lift is not None:
        rot_frame = sustained_lift - LIFT_OFFSET
        flags.append("lift_after_rotation")
    else:
        rot_frame = rot_done
        flags.append("rotation_only")

    rot_frame = max(open_frame + MIN_SEGMENT_FRAMES, min(int(rot_frame), search_end - MIN_SEGMENT_FRAMES))
    return rot_frame, flags


def _video_path_for_episode(
    root: Path, info: dict[str, Any], episode_index: int
) -> tuple[Path, float] | None:
    ep_meta = pq.read_table(root / "meta/episodes/chunk-000/file-000.parquet").to_pandas()
    row = ep_meta[ep_meta["episode_index"] == episode_index]
    if row.empty:
        return None
    row = row.iloc[0]
    chunk_idx = int(row[f"videos/{VISUAL_CAMERA}/chunk_index"])
    file_idx = int(row[f"videos/{VISUAL_CAMERA}/file_index"])
    from_ts = float(row[f"videos/{VISUAL_CAMERA}/from_timestamp"])
    video_template = info.get("video_path")
    if not video_template:
        return None
    video_path = root / video_template.format(
        video_key=VISUAL_CAMERA,
        chunk_index=chunk_idx,
        file_index=file_idx,
    )
    return video_path, from_ts


def _video_motion_scores(
    root: Path,
    info: dict[str, Any],
    episode_index: int,
    timestamps: np.ndarray,
    center_frame: int,
    *,
    window: int = VISUAL_WINDOW,
) -> dict[int, float]:
    resolved = _video_path_for_episode(root, info, episode_index)
    if resolved is None:
        return {}
    video_path, from_ts = resolved
    if not video_path.is_file():
        return {}

    lo = max(0, center_frame - window)
    hi = min(len(timestamps), center_frame + window + 1)
    if hi - lo < 3:
        return {}

    query_ts = [from_ts + float(timestamps[i]) for i in range(lo, hi)]
    try:
        frames = decode_video_frames(video_path, query_ts, tolerance_s=0.05, return_uint8=True)
    except Exception as exc:  # noqa: BLE001 - optional visual refinement
        logger.debug("Video refine skipped for ep %s: %s", episode_index, exc)
        return {}

    arr = frames.numpy() if hasattr(frames, "numpy") else np.asarray(frames)
    scores: dict[int, float] = {}
    for offset in range(1, arr.shape[0]):
        frame_idx = lo + offset
        diff = np.mean(np.abs(arr[offset].astype(np.int16) - arr[offset - 1].astype(np.int16)))
        scores[frame_idx] = float(diff)
    return scores


def _refine_with_video(
    root: Path,
    info: dict[str, Any],
    episode_index: int,
    timestamps: np.ndarray,
    candidate_frame: int,
    *,
    prefer_after: bool = True,
) -> int:
    scores = _video_motion_scores(root, info, episode_index, timestamps, candidate_frame)
    if not scores:
        return candidate_frame

    lo = max(0, candidate_frame - VISUAL_WINDOW)
    hi = min(len(timestamps) - 1, candidate_frame + VISUAL_WINDOW)
    search = range(candidate_frame, hi + 1) if prefer_after else range(lo, candidate_frame + 1)
    best_frame = candidate_frame
    best_score = float("inf")
    for frame in search:
        score = scores.get(frame, float("inf"))
        if score < best_score:
            best_score = score
            best_frame = frame
    return int(best_frame)


def auto_transitions_from_left_arm(
    *,
    gripper: np.ndarray,
    j6: np.ndarray,
    timestamps: np.ndarray,
    episode_length: int,
    subtask_vocab: list[str],
    j2: np.ndarray | None = None,
    j1: np.ndarray | None = None,
    j3: np.ndarray | None = None,
    root: Path | None = None,
    info: dict[str, Any] | None = None,
    episode_index: int = -1,
    refine_rotation_with_video: bool = False,
) -> LeftAutoAnnotateResult:
    """Build 4 subtask transitions for the left-arm pick-rotate-place task.

    Chronological mapping (matches typical ui50 traces in gyl_left_raw):
      - s1 -> s2 at **open gripper** (C->O at the center box)
      - s2 -> s3 at **rotation complete** (left_j6 + 90 deg after open)
      - s3 -> s4 at **close gripper** (O->C at the left base)
    """
    if len(subtask_vocab) < 4:
        raise ValueError("left-arm auto annotator expects at least 4 subtasks")

    events = debounced_ui50_events(gripper)
    flags: list[str] = []
    ep_len = max(int(episode_length), 1)

    open_raw = _find_first_event_frame(events, "C", "O")
    close_raw = _find_last_event_frame(events, "O", "C")
    if close_raw is None:
        close_raw = _find_first_event_frame(events, "O", "C")

    if open_raw is None:
        flags.append("missing_open_C->O")
    if close_raw is None:
        flags.append("missing_close_O->C")
    if _count_events(events, "C", "O") > 1:
        flags.append(f"multiple_C->O({_count_events(events, 'C', 'O')})")
    if _count_events(events, "O", "C") > 1:
        flags.append(f"multiple_O->C({_count_events(events, 'O', 'C')})")
    if len(events) > 4:
        flags.append(f"many_transitions({len(events)})")

    if open_raw is None:
        open_frame = min(int(ep_len * 0.25), ep_len - 3)
        flags.append("fallback_open")
    else:
        open_frame = _settled_gripper_frame(gripper, open_raw, direction="open")

    if close_raw is None:
        close_frame = min(int(ep_len * 0.85), ep_len - 1)
        flags.append("fallback_close")
    else:
        close_frame = _settled_gripper_frame(gripper, close_raw, direction="close")

    rot_frame, rot_flags = _rotation_complete_frame(
        j6,
        open_frame,
        ep_len,
        close_frame=close_frame,
        j1=j1,
        j2=j2,
        j3=j3,
    )
    flags.extend(rot_flags)

    if root is not None and info is not None and episode_index >= 0:
        open_frame = _refine_with_video(
            root, info, episode_index, timestamps, open_frame, prefer_after=True
        )
        close_frame = _refine_with_video(
            root, info, episode_index, timestamps, close_frame, prefer_after=True
        )

    if not (0 < open_frame < rot_frame < close_frame < ep_len - 1):
        flags.append("boundary_order_invalid")
        ordered = sorted({max(1, open_frame), max(2, rot_frame), max(3, close_frame)})
        while len(ordered) < 3:
            ordered.append(min(ep_len - 2, ordered[-1] + MIN_SEGMENT_FRAMES))
        open_frame, rot_frame, close_frame = ordered[0], ordered[1], min(ordered[2], ep_len - 2)

    if rot_frame - open_frame < MIN_SEGMENT_FRAMES:
        flags.append("rotate_segment_too_short")
    if close_frame - rot_frame < MIN_SEGMENT_FRAMES:
        flags.append("lift_segment_too_short")
    if ep_len - 1 - close_frame < MIN_SEGMENT_FRAMES:
        flags.append("return_segment_too_short")

    transitions = [
        {"frame": 0, "subtask": subtask_vocab[0]},
        {"frame": int(open_frame), "subtask": subtask_vocab[1]},
        {"frame": int(rot_frame), "subtask": subtask_vocab[2]},
        {"frame": int(close_frame), "subtask": subtask_vocab[3]},
    ]
    return LeftAutoAnnotateResult(
        episode_index=episode_index,
        transitions=transitions,
        events=events,
        flags=flags,
        boundary_frames={
            "open_gripper": int(open_frame),
            "rotation_complete": int(rot_frame),
            "close_gripper": int(close_frame),
        },
    )


def fill_annotations_from_left_arm(
    *,
    dataset_root: Path | str,
    annotations_path: Path | str | None = None,
    preserve_episodes: set[int] | None = None,
    mark_auto_completed: bool = True,
    refine_with_video: bool = True,
) -> tuple[AnnotationStore, list[LeftAutoAnnotateResult]]:
    """Fill left-arm subtask transitions using gripper + j6 (+ optional video refine)."""
    root = Path(dataset_root)
    path = Path(annotations_path) if annotations_path is not None else root / "annotations" / "subtask_segments.json"
    store = load_annotations(path)
    preserve = preserve_episodes if preserve_episodes is not None else set(store.completed_episodes)

    df, info = _load_parquet_frames(root)
    ui50_idx = _action_left_ui50_index(info)
    j1_idx = _state_left_j1_index(info)
    j2_idx = _state_left_j2_index(info)
    j3_idx = _state_left_j3_index(info)
    j6_idx = _state_left_j6_index(info)
    total_eps = int(info["total_episodes"])
    lengths = _episode_lengths(root, total_eps)

    review_results: list[LeftAutoAnnotateResult] = []

    for ep in range(total_eps):
        if ep in preserve and store.get_episode_transitions(ep):
            continue

        sub = df[df["episode_index"] == ep].sort_values("frame_index")
        ep_len = lengths.get(ep, len(sub))
        if ep_len <= 0 or len(sub) == 0:
            continue

        gripper = np.array([row[ui50_idx] for row in sub["action"]])
        j6 = np.array([row[j6_idx] for row in sub["observation.state"]])
        j1 = np.array([row[j1_idx] for row in sub["observation.state"]])
        j2 = np.array([row[j2_idx] for row in sub["observation.state"]])
        j3 = np.array([row[j3_idx] for row in sub["observation.state"]])
        timestamps = sub["timestamp"].to_numpy(dtype=np.float64)

        result = auto_transitions_from_left_arm(
            gripper=gripper,
            j6=j6,
            j1=j1,
            j2=j2,
            j3=j3,
            timestamps=timestamps,
            episode_length=ep_len,
            subtask_vocab=store.subtask_vocab,
            root=root if refine_with_video else None,
            info=info if refine_with_video else None,
            episode_index=ep,
            refine_rotation_with_video=refine_with_video,
        )
        result.episode_index = ep
        store.set_episode_transitions(ep, result.transitions)

        if result.needs_review:
            review_results.append(result)
        elif mark_auto_completed and not store.is_completed(ep):
            store.mark_completed(ep)

    save_annotations(path, store)

    review_path = path.parent / "review_episodes_ui50.json"
    review_payload = {
        "boundary_mapping": {
            "s1_to_s2": "open gripper (C->O) at center box",
            "s2_to_s3": "rotation complete (left_j6 + 90 deg after open)",
            "s3_to_s4": "close gripper (O->C) at left base",
        },
        "thresholds": {
            "open": GRIPPER_OPEN,
            "close": GRIPPER_CLOSE,
            "rotation_gate_deg": ROTATION_GATE_DEG,
            "rotation_target_deg": ROTATION_TARGET_DEG,
            "post_lift_rot_deg": POST_LIFT_ROT_DEG,
            "visual_window": VISUAL_WINDOW,
        },
        "episodes": [
            {
                "episode_index": r.episode_index,
                "flags": r.flags,
                "boundary_frames": r.boundary_frames,
                "events": [{"frame": f, "from": a, "to": b} for f, a, b in r.events],
                "transitions": r.transitions,
            }
            for r in sorted(review_results, key=lambda item: item.episode_index)
        ],
    }
    review_path.write_text(json.dumps(review_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    logger.info(
        "Auto-filled left-arm annotations: %d episodes need review, saved to %s",
        len(review_results),
        review_path,
    )
    return store, review_results


def patch_rotation_transitions_only(
    *,
    dataset_root: Path | str,
    annotations_path: Path | str | None = None,
) -> tuple[int, list[int]]:
    """Recompute only the rotate->lift boundary (transitions[2]); keep all other frames unchanged."""
    root = Path(dataset_root)
    path = Path(annotations_path) if annotations_path is not None else root / "annotations" / "subtask_segments.json"
    store = load_annotations(path)

    df, info = _load_parquet_frames(root)
    j1_idx = _state_left_j1_index(info)
    j2_idx = _state_left_j2_index(info)
    j3_idx = _state_left_j3_index(info)
    j6_idx = _state_left_j6_index(info)
    lengths = _episode_lengths(root, int(info["total_episodes"]))

    changed = 0
    flagged: list[int] = []

    for ep_key, payload in store.episodes.items():
        transitions = payload.get("transitions", [])
        if len(transitions) < 4:
            continue
        ep = int(ep_key)
        open_frame = int(transitions[1]["frame"])
        close_frame = int(transitions[3]["frame"])
        old_rot = int(transitions[2]["frame"])

        sub = df[df["episode_index"] == ep].sort_values("frame_index")
        ep_len = lengths.get(ep, len(sub))
        if len(sub) == 0:
            continue

        j6 = np.array([row[j6_idx] for row in sub["observation.state"]])
        j1 = np.array([row[j1_idx] for row in sub["observation.state"]])
        j2 = np.array([row[j2_idx] for row in sub["observation.state"]])
        j3 = np.array([row[j3_idx] for row in sub["observation.state"]])

        new_rot, rot_flags = _rotation_complete_frame(
            j6,
            open_frame,
            ep_len,
            close_frame=close_frame,
            j1=j1,
            j2=j2,
            j3=j3,
        )
        new_rot = max(open_frame + MIN_SEGMENT_FRAMES, min(new_rot, close_frame - MIN_SEGMENT_FRAMES))

        if new_rot != old_rot:
            transitions[2]["frame"] = int(new_rot)
            store.episodes[ep_key] = {"transitions": transitions}
            changed += 1
        if rot_flags:
            flagged.append(ep)

    save_annotations(path, store)
    logger.info(
        "Patched rotate->lift boundary for %d episodes (%d flagged), saved to %s",
        changed,
        len(flagged),
        path,
    )
    return changed, flagged
