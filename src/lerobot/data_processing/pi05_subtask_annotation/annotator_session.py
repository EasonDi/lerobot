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

"""Shared annotation session logic for web and OpenCV UIs."""

from __future__ import annotations

import html
import logging
from dataclasses import dataclass, field
from pathlib import Path

from lerobot.datasets import LeRobotDataset
from lerobot.datasets.dataset_metadata import LeRobotDatasetMetadata

from .episode_loader import episode_task_text, resolve_camera_keys
from .segment_io import AnnotationStore, default_annotations_path, load_annotations, save_annotations
from .segments import (
    apply_subtask_at_frame,
    normalize_transitions,
    subtask_for_frame,
    transitions_to_segments,
    undo_last_transition,
)

logger = logging.getLogger(__name__)

SEGMENT_COLORS = [
    "#50b4ff",
    "#78dc78",
    "#b48cff",
    "#64dcdc",
    "#a0a0ff",
    "#c8b478",
    "#ffa0a0",
    "#b4ffb4",
]

MIN_PLAYBACK_SPEED = 0.25
MAX_PLAYBACK_SPEED = 16.0


def clamp_playback_speed(speed: float) -> float:
    return max(MIN_PLAYBACK_SPEED, min(MAX_PLAYBACK_SPEED, speed))


@dataclass
class AnnotatorConfig:
    repo_id: str
    root: Path | str | None
    subtask_vocab: list[str]
    camera_keys: list[str] | None = None
    episodes: list[int] | None = None
    resume: bool = True
    playback_fps: float | None = None
    playback_speed: float = 1.0
    jump_seconds: float = 5.0
    annotations_path: Path | None = None


@dataclass
class AnnotatorSession:
    cfg: AnnotatorConfig
    meta: LeRobotDatasetMetadata
    store: AnnotationStore
    annotations_path: Path
    camera_keys: list[str] = field(default_factory=list)
    dataset_fps: float = 30.0
    episode_indices: list[int] = field(default_factory=list)
    queue_pos: int = 0
    ep_dataset: LeRobotDataset | None = None
    current_episode: int = 0
    episode_length: int = 0
    frame_index: int = 0
    transitions: list[dict[str, int | str]] = field(default_factory=list)
    task_text: str = ""
    playing: bool = False
    playback_speed: float = 1.0
    timeline_bar: tuple[int, int, int] | None = None  # y0, y1, width for mouse scrub

    @classmethod
    def create(cls, cfg: AnnotatorConfig) -> AnnotatorSession:
        meta = LeRobotDatasetMetadata(cfg.repo_id, root=cfg.root)
        dataset_root = Path(meta.root)
        annotations_path = cfg.annotations_path or default_annotations_path(dataset_root)
        store = load_annotations(annotations_path, subtask_vocab=cfg.subtask_vocab)
        camera_keys = resolve_camera_keys(meta, cfg.camera_keys)

        episode_indices = cfg.episodes if cfg.episodes is not None else list(range(meta.total_episodes))

        session = cls(
            cfg=cfg,
            meta=meta,
            store=store,
            annotations_path=annotations_path,
            camera_keys=camera_keys,
            dataset_fps=float(cfg.playback_fps or meta.fps),
            episode_indices=episode_indices,
            playback_speed=clamp_playback_speed(cfg.playback_speed),
        )
        if not episode_indices:
            return session

        if cfg.resume and all(store.is_completed(ep) for ep in episode_indices):
            logger.info(
                "All %d requested episodes are already annotated. "
                "Use --resume false to review or edit saved episodes.",
                len(episode_indices),
            )
            return session

        start_pos = 0
        if cfg.resume:
            for idx, ep in enumerate(episode_indices):
                if not store.is_completed(ep):
                    start_pos = idx
                    break
        session.load_episode_at_queue(start_pos)
        return session

    @property
    def can_go_previous(self) -> bool:
        return self.queue_pos > 0

    @property
    def can_go_next(self) -> bool:
        return self.queue_pos + 1 < len(self.episode_indices)

    @property
    def effective_fps(self) -> float:
        return max(1.0, self.dataset_fps * self.playback_speed)

    @property
    def jump_frames(self) -> int:
        return max(1, int(self.effective_fps * self.cfg.jump_seconds))

    @property
    def total_episodes(self) -> int:
        return self.meta.total_episodes

    @property
    def progress_text(self) -> str:
        done = len(self.store.completed_episodes)
        completed_tag = " [saved]" if self.store.is_completed(self.current_episode) else ""
        return (
            f"Completed {done}/{self.total_episodes} episodes | "
            f"nav {self.queue_pos + 1}/{max(len(self.episode_indices), 1)} | "
            f"episode {self.current_episode}{completed_tag}"
        )

    def load_episode_at_queue(self, queue_pos: int) -> None:
        if not self.episode_indices:
            return
        self.queue_pos = max(0, min(queue_pos, len(self.episode_indices) - 1))
        ep_idx = self.episode_indices[self.queue_pos]
        self.ep_dataset = LeRobotDataset(self.cfg.repo_id, root=self.cfg.root, episodes=[ep_idx])
        self.current_episode = ep_idx
        meta_len = int(self.meta.episodes["length"][ep_idx])
        self.episode_length = len(self.ep_dataset)
        if self.episode_length != meta_len:
            logger.warning(
                "Episode %d metadata length (%d) != loaded frames (%d); using loaded count",
                ep_idx,
                meta_len,
                self.episode_length,
            )
        self.task_text = episode_task_text(self.ep_dataset, ep_idx)
        self.transitions = self.store.get_episode_transitions(ep_idx) or [
            {"frame": 0, "subtask": self.cfg.subtask_vocab[0]}
        ]
        self.frame_index = 0
        self.playing = False

    def clamp_frame_index(self) -> None:
        """Keep ``frame_index`` within the loaded episode."""
        self.set_frame(self.frame_index)

    def current_subtask(self) -> str:
        segments = transitions_to_segments(
            self.transitions,
            self.episode_length,
            default_subtask=self.cfg.subtask_vocab[0],
        )
        return subtask_for_frame(segments, self.frame_index)

    def set_frame(self, frame_index: int) -> None:
        self.frame_index = max(0, min(int(frame_index), max(self.episode_length - 1, 0)))

    def toggle_play(self) -> None:
        self.playing = not self.playing

    def pause(self) -> None:
        self.playing = False

    def tick_frame(self) -> None:
        if not self.playing:
            return
        if self.frame_index >= self.episode_length - 1:
            self.playing = False
            return
        self.set_frame(self.frame_index + 1)

    def adjust_speed(self, delta: float) -> None:
        self.playback_speed = clamp_playback_speed(self.playback_speed + delta)

    def jump(self, direction: int) -> None:
        self.set_frame(self.frame_index + direction * self.jump_frames)
        self.pause()

    def apply_subtask(self, vocab_index: int) -> None:
        if vocab_index < 0 or vocab_index >= len(self.cfg.subtask_vocab):
            return
        self.transitions = apply_subtask_at_frame(
            self.transitions,
            frame_index=self.frame_index,
            subtask=self.cfg.subtask_vocab[vocab_index],
        )
        self.pause()
        self.save_draft()

    def undo(self) -> None:
        self.transitions = undo_last_transition(self.transitions) or [
            {"frame": 0, "subtask": self.cfg.subtask_vocab[0]}
        ]
        self.pause()
        self.save_draft()

    def reset_episode(self) -> None:
        self.transitions = [{"frame": 0, "subtask": self.cfg.subtask_vocab[0]}]
        self.frame_index = 0
        self.pause()
        self.save_draft()

    def save_draft(self) -> bool:
        """Persist in-progress transitions without marking the episode completed."""
        if self.ep_dataset is None or self.episode_length <= 0:
            return False
        try:
            normalized = normalize_transitions(
                self.transitions,
                episode_length=self.episode_length,
                default_subtask=self.cfg.subtask_vocab[0],
            )
            self.store.set_episode_transitions(
                self.current_episode,
                [{"frame": t.frame, "subtask": t.subtask} for t in normalized],
            )
            save_annotations(self.annotations_path, self.store)
            return True
        except ValueError:
            return False

    def save_episode(self) -> str:
        normalize_transitions(
            self.transitions,
            episode_length=self.episode_length,
            default_subtask=self.cfg.subtask_vocab[0],
        )
        self.store.set_episode_transitions(self.current_episode, self.transitions)
        self.store.mark_completed(self.current_episode)
        save_annotations(self.annotations_path, self.store)
        msg = f"Saved episode {self.current_episode} ({len(self.transitions)} transitions)"
        logger.info(msg)
        return msg

    def skip_episode(self) -> str:
        self.store.mark_skipped(self.current_episode)
        save_annotations(self.annotations_path, self.store)
        return f"Skipped episode {self.current_episode}"

    def next_episode(self) -> bool:
        if not self.can_go_next:
            return False
        self.load_episode_at_queue(self.queue_pos + 1)
        return True

    def previous_episode(self) -> bool:
        if not self.can_go_previous:
            return False
        self.load_episode_at_queue(self.queue_pos - 1)
        return True

    def go_to_previous_episode(self) -> str:
        self.pause()
        self.save_draft()
        if not self.previous_episode():
            return "Already at the first episode"
        status = "draft restored" if not self.store.is_completed(self.current_episode) else "saved labels loaded"
        return f"← episode {self.current_episode} ({status})"

    def go_to_next_episode(self) -> str:
        self.pause()
        self.save_draft()
        if not self.next_episode():
            return "Already at the last episode"
        status = "draft restored" if not self.store.is_completed(self.current_episode) else "saved labels loaded"
        return f"→ episode {self.current_episode} ({status})"

    def save_and_next(self) -> tuple[str, bool]:
        self.pause()
        msg = self.save_episode()
        has_next = self.next_episode()
        if has_next:
            msg += f" → episode {self.current_episode}"
        else:
            msg += " (all queued episodes done)"
        return msg, has_next

    def skip_and_next(self) -> tuple[str, bool]:
        self.pause()
        msg = self.skip_episode()
        has_next = self.next_episode()
        if has_next:
            msg += f" → episode {self.current_episode}"
        else:
            msg += " (all queued episodes done)"
        return msg, has_next

    def timeline_segments_data(self) -> list[dict[str, int | str]]:
        """JSON-serializable colored segments for canvas timeline rendering."""
        segments = transitions_to_segments(
            self.transitions,
            self.episode_length,
            default_subtask=self.cfg.subtask_vocab[0],
        )
        return [
            {
                "name": segment.name,
                "start": segment.start_frame,
                "end": segment.end_frame,
                "color": SEGMENT_COLORS[idx % len(SEGMENT_COLORS)],
            }
            for idx, segment in enumerate(segments)
        ]

    def client_state(self) -> dict[str, object]:
        """Snapshot for FastAPI / WebSocket clients."""
        max_frame = max(self.episode_length - 1, 0)
        return {
            "progress": self.progress_text,
            "status": (
                f"Episode {self.current_episode} | {self.task_text[:200]} | "
                f"playback {self.effective_fps:.1f} fps ({self.playback_speed:.2f}x)"
            ),
            "current_subtask": self.current_subtask(),
            "frame_index": self.frame_index,
            "max_frame": max_frame,
            "episode_length": self.episode_length,
            "playing": self.playing,
            "playback_speed": self.playback_speed,
            "min_playback_speed": MIN_PLAYBACK_SPEED,
            "max_playback_speed": MAX_PLAYBACK_SPEED,
            "dataset_fps": self.dataset_fps,
            "effective_fps": self.effective_fps,
            "current_episode": self.current_episode,
            "task_text": self.task_text,
            "camera_keys": self.camera_keys,
            "subtask_vocab": self.cfg.subtask_vocab,
            "transitions": list(self.transitions),
            "timeline_segments": self.timeline_segments_data(),
            "can_go_previous": self.can_go_previous,
            "can_go_next": self.can_go_next,
            "annotations_path": str(self.annotations_path),
        }

    def timeline_bar_html(self) -> str:
        """Colored segment bar only (stable while scrubbing/playing)."""
        segments = transitions_to_segments(
            self.transitions,
            self.episode_length,
            default_subtask=self.cfg.subtask_vocab[0],
        )
        if self.episode_length <= 0:
            return ""
        parts: list[str] = []
        for idx, segment in enumerate(segments):
            width_pct = 100.0 * (segment.end_frame - segment.start_frame) / self.episode_length
            color = SEGMENT_COLORS[idx % len(SEGMENT_COLORS)]
            label = html.escape(segment.name)
            parts.append(
                f'<div title="{label}" style="flex:0 0 {width_pct:.3f}%;background:{color};'
                f'height:100%;border-right:1px solid #222;"></div>'
            )
        return "".join(parts)

    def timeline_html(self) -> str:
        """Full timeline HTML (colored segments + cursor + footer)."""
        bar_html = self.timeline_bar_html()
        if self.episode_length <= 0:
            return ""
        cursor_pct = 100.0 * self.frame_index / max(self.episode_length - 1, 1)
        return f"""
<div style="font-family:sans-serif;color:#ddd;">
  <div style="position:relative;height:28px;background:#333;border-radius:6px;overflow:hidden;display:flex;">
    {bar_html}
    <div style="position:absolute;top:0;bottom:0;width:2px;background:#fff;left:{cursor_pct:.2f}%;pointer-events:none;"></div>
  </div>
  <div style="margin-top:6px;font-size:12px;color:#aaa;">
    frame {self.frame_index}/{max(self.episode_length - 1, 0)} |
    t={self.frame_index / self.dataset_fps:.2f}s |
    speed {self.playback_speed:.2f}x |
    {'PLAY' if self.playing else 'PAUSE'}
  </div>
</div>
"""
