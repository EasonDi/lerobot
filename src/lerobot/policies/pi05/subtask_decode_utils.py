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

"""Helpers for PI05 subtask autoregressive decoding and candidate matching."""

from __future__ import annotations

from difflib import get_close_matches

import torch
from torch import Tensor


def sample_next_token(
    logits: Tensor,
    *,
    temperature: float = 0.0,
    top_p: float = 1.0,
    top_k: int = 0,
) -> Tensor:
    """Sample or greedily select the next token from ``logits`` of shape ``(batch, vocab)``."""
    if temperature <= 0.0:
        return torch.argmax(logits, dim=-1)

    scaled = logits / temperature
    if top_k > 0:
        top_values, _ = torch.topk(scaled, min(top_k, scaled.shape[-1]), dim=-1)
        threshold = top_values[:, [-1]]
        scaled = scaled.masked_fill(scaled < threshold, float("-inf"))
    if top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(scaled, descending=True, dim=-1)
        cumulative_probs = sorted_logits.softmax(dim=-1).cumsum(dim=-1)
        remove = cumulative_probs > top_p
        remove[..., 0] = False
        sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
        scaled = torch.zeros_like(scaled).scatter(-1, sorted_indices, sorted_logits)

    probs = scaled.softmax(dim=-1)
    return torch.multinomial(probs, num_samples=1).squeeze(-1)


def map_to_nearest_candidate(text: str, candidates: list[str], *, cutoff: float = 0.5) -> str:
    """Map decoded subtask text to the closest entry in ``candidates``."""
    cleaned = text.strip()
    if not cleaned or not candidates:
        return cleaned
    if cleaned in candidates:
        return cleaned
    matches = get_close_matches(cleaned, candidates, n=1, cutoff=cutoff)
    return matches[0] if matches else cleaned


def should_stop_subtask_decode(
    token_ids: list[int],
    tokenizer,
    *,
    eos_token_id: int | None = None,
) -> bool:
    """Return True when AR subtask decoding should stop."""
    if not token_ids:
        return False
    if eos_token_id is not None and token_ids[-1] == eos_token_id:
        return True
    if tokenizer is None:
        return False
    decoded = tokenizer.decode(token_ids, skip_special_tokens=True)
    suffix = decoded.split("Action:")[-1] if "Action:" in decoded else decoded
    return "\n" in suffix


def last_valid_lang_indices(lang_masks: Tensor, num_image_tokens: int) -> Tensor:
    """Index of the last valid language token in the prefix output, per batch row."""
    counts = lang_masks.long().sum(dim=1).clamp(min=1)
    return num_image_tokens + counts - 1
