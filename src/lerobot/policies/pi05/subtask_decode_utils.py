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

from dataclasses import dataclass
from difflib import get_close_matches

import torch
from torch import Tensor


def _is_char_offset_pair(value: object) -> bool:
    return isinstance(value, (list, tuple)) and len(value) == 2 and all(isinstance(x, int) for x in value)


def normalize_token_offset_mapping(offsets: object) -> list[tuple[int, int]]:
    """Normalize Hugging Face ``offset_mapping`` to ``[(start, end), ...]``.

    Tokenizers may return either a single sequence ``[(s, e), ...]`` or a one-item batch
    ``[[(s, e), ...]]`` depending on the backend and call site.
    """
    if offsets is None:
        return []
    if isinstance(offsets, torch.Tensor):
        rows = offsets.tolist()
    else:
        rows = list(offsets)
    if not rows:
        return []

    first = rows[0]
    if (
        isinstance(first, (list, tuple))
        and first
        and isinstance(first[0], (list, tuple))
    ):
        rows = list(first)

    if rows and _is_char_offset_pair(rows[0]):
        return [(int(start), int(end)) for start, end in rows]

    return [(int(start), int(end)) for start, end in rows]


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


def mask_logits_to_allowed(logits: Tensor, allowed_token_ids: list[int]) -> Tensor:
    """Mask ``logits`` so only ``allowed_token_ids`` remain finite."""
    if not allowed_token_ids:
        return logits
    masked = logits.clone()
    disallowed = torch.ones(logits.shape[-1], dtype=torch.bool, device=logits.device)
    disallowed[allowed_token_ids] = False
    masked[..., disallowed] = float("-inf")
    return masked


def subtask_suffix_token_ids(prefix_text: str, subtask: str, tokenizer) -> list[int]:
    """Return token ids belonging to ``subtask`` when tokenizing ``prefix_text + subtask`` jointly."""
    full = prefix_text + subtask
    tokenized = tokenizer(full, add_special_tokens=True, return_offsets_mapping=True)
    ids = tokenized["input_ids"]
    attn = tokenized["attention_mask"]
    if isinstance(ids, torch.Tensor):
        ids = ids[0].tolist() if ids.ndim >= 2 else ids.tolist()
        attn = attn[0].tolist() if attn.ndim >= 2 else attn.tolist()
    elif ids and isinstance(ids[0], list):
        ids = ids[0]
        attn = attn[0]
    offsets = normalize_token_offset_mapping(tokenized.get("offset_mapping"))

    prefix_char_len = len(prefix_text)
    suffix_ids: list[int] = []
    for idx, token_id in enumerate(ids):
        if not attn[idx]:
            continue
        if offsets:
            start, end = offsets[idx]
            if end <= prefix_char_len:
                continue
        suffix_ids.append(int(token_id))
    return suffix_ids


@dataclass
class SubtaskConstrainedDecoder:
    """Prefix-constrained decoder over a fixed list of subtask strings."""

    token_paths: list[list[int]]
    candidates: list[str]

    def allowed_next_tokens(self, generated_suffix: list[int]) -> list[int]:
        allowed: set[int] = set()
        for path in self.token_paths:
            if len(generated_suffix) > len(path):
                continue
            if path[: len(generated_suffix)] == generated_suffix:
                if len(generated_suffix) < len(path):
                    allowed.add(path[len(generated_suffix)])
        return sorted(allowed)

    def is_complete(self, generated_suffix: list[int]) -> bool:
        return any(generated_suffix == path for path in self.token_paths)


def build_subtask_constrained_decoder(
    prefix_text: str,
    candidates: list[str],
    tokenizer,
) -> SubtaskConstrainedDecoder | None:
    """Build a constrained decoder for ``candidates`` after ``prefix_text``."""
    if not candidates:
        return None
    token_paths: list[list[int]] = []
    matched_candidates: list[str] = []
    for cand in candidates:
        suffix_ids = subtask_suffix_token_ids(prefix_text, cand, tokenizer)
        if suffix_ids:
            token_paths.append(suffix_ids)
            matched_candidates.append(cand)
    if not token_paths:
        return None
    return SubtaskConstrainedDecoder(token_paths=token_paths, candidates=matched_candidates)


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


def truncate_tokens_before_subtask(
    tokens: Tensor,
    masks: Tensor,
    token_loss_mask: Tensor,
    token_ar_mask: Tensor | None = None,
) -> tuple[Tensor, Tensor, Tensor | None]:
    """Zero language slots from the first supervised subtask token onward.

    Training batches already contain the full ``Action: {gt}\\n`` sequence. Scheduled
    sampling must regenerate that span from the ``Action:`` boundary, so this helper
    restores the inference-time prefix used by :meth:`generate_subtask_tokens`.
    """
    out_tokens = tokens.clone()
    out_masks = masks.clone()
    out_ar = token_ar_mask.clone() if token_ar_mask is not None else None
    batch_size = tokens.shape[0]
    for batch_idx in range(batch_size):
        supervised = token_loss_mask[batch_idx].nonzero(as_tuple=False)
        if supervised.numel() == 0:
            continue
        start = int(supervised[0].item())
        out_tokens[batch_idx, start:] = 0
        out_masks[batch_idx, start:] = False
        if out_ar is not None:
            out_ar[batch_idx, start:] = 0
    return out_tokens, out_masks, out_ar
