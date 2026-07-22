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
from pathlib import Path
from typing import TYPE_CHECKING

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
