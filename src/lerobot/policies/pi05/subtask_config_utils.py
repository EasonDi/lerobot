#!/usr/bin/env python

# Copyright 2025 Physical Intelligence and The HuggingFace Inc. team. All rights reserved.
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

"""PI05 subtask configuration helpers for training and deployment."""

from __future__ import annotations

import json
import logging
from collections import defaultdict
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
from lerobot.configs import PreTrainedConfig
from lerobot.datasets.dataset_metadata import LeRobotDatasetMetadata
from lerobot.datasets.sampler import (
    EpisodeAwareSampler,
    EpisodeAwareWeightedSampler,
    compute_balanced_frame_weights,
)

from .configuration_pi05 import PI05Config

if TYPE_CHECKING:
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

logger = logging.getLogger(__name__)

# Supervised / generated text near phase boundaries: ``{curr} | Next: {next}``.
SUBTASK_NEXT_SEPARATOR = " | Next: "


def format_subtask_with_next(current: str, next_subtask: str, *, separator: str = SUBTASK_NEXT_SEPARATOR) -> str:
    """Format current + next subtask for the ``Action:`` language span."""
    return f"{current.strip()}{separator}{next_subtask.strip()}"


def split_current_and_next_subtask(
    text: str, *, separator: str = SUBTASK_NEXT_SEPARATOR
) -> tuple[str, str | None]:
    """Split ``curr`` / optional ``next`` from a (possibly boundary) subtask string."""
    text = text.strip()
    if separator in text:
        current, nxt = text.split(separator, 1)
        return current.strip(), nxt.strip() or None
    return text, None


def build_boundary_next_subtask_texts(
    hf_dataset,
    *,
    subtask_key: str = "subtask",
    boundary_frames: int = 8,
    separator: str = SUBTASK_NEXT_SEPARATOR,
) -> tuple[dict[int, str], list[str]]:
    """Derive per-frame subtask strings with optional ``Next`` near phase boundaries.

    Does not modify the underlying dataset. For each episode:

    - If a later different phase exists and distance-to-change ``<= boundary_frames``,
      use ``{curr} | Next: {next_phase}``.
    - If this is the last phase and distance-to-episode-end ``<= boundary_frames``,
      use ``{curr} | Next: {first_phase}`` (cyclic tasks / env reset loops).
    - Otherwise keep ``{curr}`` only.

    Returns:
        ``(texts_by_global_index, boundary_candidate_strings)``
    """
    if boundary_frames < 1:
        raise ValueError(f"boundary_frames must be >= 1, got {boundary_frames}")
    if subtask_key not in hf_dataset.column_names:
        raise ValueError(f"Dataset is missing subtask column {subtask_key!r}")

    episodes: dict[int, list[tuple[int, int, str]]] = defaultdict(list)
    for row_i in range(len(hf_dataset)):
        row = hf_dataset[int(row_i)]
        ep = int(row["episode_index"])
        gidx = int(row["index"])
        frame_idx = int(row["frame_index"]) if "frame_index" in row else int(row_i)
        sub = str(row[subtask_key]).strip()
        episodes[ep].append((frame_idx, gidx, sub))

    texts_by_index: dict[int, str] = {}
    boundary_candidates: set[str] = set()

    for rows in episodes.values():
        rows.sort(key=lambda item: item[0])
        subs = [sub for _, _, sub in rows]
        if not subs:
            continue
        first_phase = subs[0]
        num_frames = len(rows)
        for t, (_, gidx, curr) in enumerate(rows):
            next_change: int | None = None
            for t2 in range(t + 1, num_frames):
                if subs[t2] != curr:
                    next_change = t2
                    break
            if next_change is not None:
                dist = next_change - t
                next_label = subs[next_change]
            else:
                dist = (num_frames - 1) - t
                next_label = first_phase

            if dist <= boundary_frames and next_label != curr:
                text = format_subtask_with_next(curr, next_label, separator=separator)
                texts_by_index[gidx] = text
                boundary_candidates.add(text)
            else:
                texts_by_index[gidx] = curr

    return texts_by_index, sorted(boundary_candidates)


class BoundaryNextSubtaskDataset:
    """Dataset wrapper that overrides ``subtask`` text in memory from a precomputed map."""

    def __init__(
        self,
        dataset: Any,
        texts_by_index: dict[int, str],
        *,
        subtask_key: str = "subtask",
    ):
        self._dataset = dataset
        self._texts_by_index = texts_by_index
        self._subtask_key = subtask_key

    def __len__(self) -> int:
        return len(self._dataset)

    def __getitem__(self, index: int):
        item = self._dataset[index]
        if self._subtask_key not in item:
            return item
        frame_index = item.get("index")
        if frame_index is None:
            return item
        if isinstance(frame_index, torch.Tensor):
            frame_index = int(frame_index.item())
        else:
            frame_index = int(frame_index)
        text = self._texts_by_index.get(frame_index)
        if text is None:
            return item
        item = dict(item)
        item[self._subtask_key] = text
        return item

    def __getattr__(self, name: str):
        return getattr(self._dataset, name)


def maybe_apply_boundary_next_subtask(dataset: Any, cfg: PI05Config) -> Any:
    """Wrap ``dataset`` so boundary frames use ``curr | Next: next`` without writing labels."""
    if not cfg.subtask_predict_next_at_boundary:
        return dataset
    if not cfg.enable_subtask_loss:
        raise ValueError("subtask_predict_next_at_boundary requires enable_subtask_loss=True")

    reader = dataset._ensure_reader()
    if reader.hf_dataset is None:
        reader.load_and_activate()
    hf_dataset = reader.hf_dataset
    if hf_dataset is None:
        raise RuntimeError("Cannot build boundary next-subtask map without a loaded hf_dataset.")

    texts_by_index, boundary_candidates = build_boundary_next_subtask_texts(
        hf_dataset,
        subtask_key=cfg.subtask_key,
        boundary_frames=cfg.subtask_boundary_frames,
    )
    if cfg.max_subtask_tokens < 48:
        logger.warning(
            "PI05 boundary next-subtask is enabled but max_subtask_tokens=%d; "
            "consider --policy.max_subtask_tokens=64 to avoid truncating longer Action: spans.",
            cfg.max_subtask_tokens,
        )

    if boundary_candidates:
        existing = list(cfg.subtask_candidates or [])
        merged = list(dict.fromkeys([*existing, *boundary_candidates]))
        cfg.subtask_candidates = merged
        logger.info(
            "PI05: boundary next-subtask enabled (band=%d frames); "
            "added %d combined candidates (total candidates=%d)",
            cfg.subtask_boundary_frames,
            len(boundary_candidates),
            len(merged),
        )
    else:
        logger.warning(
            "PI05: subtask_predict_next_at_boundary=True but no boundary Next texts were produced "
            "(check subtask labels / boundary_frames=%d).",
            cfg.subtask_boundary_frames,
        )

    return BoundaryNextSubtaskDataset(dataset, texts_by_index, subtask_key=cfg.subtask_key)


def write_subtask_vocab_to_dataset(dataset_root: str | Path, subtask_vocab: list[str]) -> None:
    """Persist ``subtask_vocab`` into ``meta/info.json`` for PI05 candidate matching."""
    info_path = Path(dataset_root) / "meta" / "info.json"
    if not info_path.is_file():
        return
    try:
        with info_path.open(encoding="utf-8") as file:
            raw = json.load(file)
        raw["subtask_vocab"] = list(subtask_vocab)
        with info_path.open("w", encoding="utf-8") as file:
            json.dump(raw, file, indent=2)
            file.write("\n")
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("Failed to write subtask_vocab to %s: %s", info_path, exc)


def apply_pi05_subtask_dataset_defaults(cfg: PI05Config, ds_meta: LeRobotDatasetMetadata) -> None:
    """Populate ``subtask_candidates`` from dataset ``meta/info.json`` when unset."""
    if cfg.subtask_candidates is not None:
        return
    info_path = Path(ds_meta.root) / "meta" / "info.json"
    if not info_path.is_file():
        return
    try:
        with info_path.open(encoding="utf-8") as file:
            raw = json.load(file)
    except (OSError, json.JSONDecodeError):
        return
    vocab = raw.get("subtask_vocab")
    if isinstance(vocab, list) and all(isinstance(item, str) for item in vocab):
        cfg.subtask_candidates = vocab
        logger.info("PI05: loaded subtask_candidates from dataset subtask_vocab: %s", vocab)


def should_rebuild_pi05_processors_from_config(cfg: PI05Config, *, resume: bool) -> bool:
    """Return True when PI05 processors must be built from config, not a base checkpoint.

    ``lerobot/pi05_base`` ships a generic tokenizer preprocessor without subtask loss masks.
    Subtask or hierarchical inference training needs ``Pi05SubtaskTokenizerProcessorStep``.
    """
    if resume:
        return False
    if cfg.pretrained_path is None:
        return False
    return cfg.enable_subtask_loss or cfg.hierarchical_inference


def make_pi05_training_sampler(
    dataset: LeRobotDataset,
    cfg: PI05Config,
    *,
    drop_n_last_frames: int = 0,
    seed: int = 0,
):
    """Build an episode-aware sampler, optionally with subtask/task balancing for PI05."""
    episode_sampler = EpisodeAwareSampler(
        dataset.meta.episodes["dataset_from_index"],
        dataset.meta.episodes["dataset_to_index"],
        episode_indices_to_use=dataset.episodes,
        drop_n_last_frames=drop_n_last_frames,
        shuffle=False,
        seed=seed,
        absolute_to_relative_idx=getattr(dataset, "absolute_to_relative_idx", None),
    )
    if not cfg.balance_subtask_sampling and not cfg.balance_task_sampling:
        episode_sampler.shuffle = True
        return episode_sampler

    reader = dataset._ensure_reader()
    if reader.hf_dataset is None:
        reader.load_and_activate()
    hf_dataset = reader.hf_dataset
    if hf_dataset is None:
        raise RuntimeError("Cannot build balanced PI05 sampler without a loaded hf_dataset.")

    weights = compute_balanced_frame_weights(
        hf_dataset,
        episode_sampler.indices,
        balance_subtask=cfg.balance_subtask_sampling,
        balance_task=cfg.balance_task_sampling,
        subtask_key=cfg.subtask_key,
    )
    logger.info(
        "PI05: using balanced frame sampling (subtask=%s, task=%s, frames=%d)",
        cfg.balance_subtask_sampling,
        cfg.balance_task_sampling,
        len(episode_sampler.indices),
    )
    return EpisodeAwareWeightedSampler(
        episode_sampler.indices,
        weights,
        shuffle=True,
        seed=seed,
    )


def validate_pi05_subtask_dataset(cfg: PI05Config, ds_meta: LeRobotDatasetMetadata) -> None:
    """Fail fast when subtask training is enabled but the dataset lacks labels."""
    if not cfg.enable_subtask_loss:
        return
    if cfg.subtask_key not in ds_meta.features:
        available = sorted(ds_meta.features)
        raise ValueError(
            f"PI05 enable_subtask_loss=True requires '{cfg.subtask_key}' in the dataset features, "
            f"available: {available}. Annotate with lerobot-annotate-subtask or record with a "
            "subtask column before training."
        )


def warn_pi05_subtask_config_mismatch(runtime_cfg: PI05Config, checkpoint_path: str | Path) -> None:
    """Log warnings when runtime subtask flags disagree with a saved checkpoint config."""
    try:
        saved_cfg = PreTrainedConfig.from_pretrained(pretrained_name_or_path=str(checkpoint_path))
    except Exception:
        return
    if not isinstance(saved_cfg, PI05Config):
        return

    if saved_cfg.enable_subtask_loss and not runtime_cfg.enable_subtask_loss:
        logger.warning(
            "Checkpoint at %s was trained with enable_subtask_loss=True but runtime config has "
            "enable_subtask_loss=False; subtask generation and CE masking are disabled.",
            checkpoint_path,
        )
    if saved_cfg.enable_subtask_loss and runtime_cfg.enable_subtask_loss and not runtime_cfg.subtask_inference:
        logger.warning(
            "Checkpoint expects subtask inference but subtask_inference=False; "
            "actions will not condition on a predicted subtask.",
        )
    if not saved_cfg.enable_subtask_loss and runtime_cfg.enable_subtask_loss:
        logger.warning(
            "Runtime enable_subtask_loss=True but checkpoint was saved with enable_subtask_loss=False; "
            "subtask behaviour may be untrained unless you finetune further.",
        )
