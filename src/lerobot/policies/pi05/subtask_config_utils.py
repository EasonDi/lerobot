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

from lerobot.configs import PreTrainedConfig
from lerobot.datasets.dataset_metadata import LeRobotDatasetMetadata

from .configuration_pi05 import PI05Config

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
