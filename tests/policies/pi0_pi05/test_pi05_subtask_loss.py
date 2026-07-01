#!/usr/bin/env python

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

"""Lightweight unit tests for PI05 subtask auxiliary loss (no full model load)."""

from __future__ import annotations

import numpy as np
import pytest
import torch
import torch.nn as nn
from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.datasets.feature_utils import subtask_column_feature, validate_frame
from lerobot.policies.pi05 import PI05Config, PI05Policy
from lerobot.policies.pi05.modeling_pi05 import PI05Pytorch
from lerobot.policies.pi05.processor_pi05 import Pi05SubtaskTokenizerProcessorStep
from lerobot.processor.batch_processor import AddBatchDimensionComplementaryDataStep
from lerobot.processor.converters import _COMPLEMENTARY_KEYS
from lerobot.types import TransitionKey
from lerobot.utils.constants import (
    ACTION,
    OBS_LANGUAGE_ATTENTION_MASK,
    OBS_LANGUAGE_TOKEN_LOSS_MASK,
    OBS_LANGUAGE_TOKENS,
    OBS_STATE,
    SUBTASK,
)


def _encode_chars(text: str, add_special_tokens: bool) -> tuple[list[int], list[tuple[int, int]]]:
    ids = [1] if add_special_tokens else []
    offsets = [(0, 0)] if add_special_tokens else []
    for i, char in enumerate(text):
        ids.append(ord(char))
        offsets.append((i, i + 1))
    return ids, offsets


class _CharTokenizer:
    """Tiny deterministic tokenizer for mask unit tests (no Hugging Face download)."""

    def __call__(self, texts, add_special_tokens=True, max_length=None, return_offsets_mapping=False, **kwargs):
        if isinstance(texts, str):
            texts = [texts]
        batch_ids = []
        batch_mask = []
        batch_offsets = []
        for text in texts:
            ids, offsets = _encode_chars(text, add_special_tokens)
            if max_length is not None:
                ids = ids[:max_length]
                offsets = offsets[:max_length]
            mask = [1] * len(ids)
            if max_length is not None and len(ids) < max_length:
                pad = max_length - len(ids)
                ids = ids + [0] * pad
                mask = mask + [0] * pad
                offsets = offsets + [(0, 0)] * pad
            batch_ids.append(ids)
            batch_mask.append(mask)
            batch_offsets.append(offsets)
        out = {
            "input_ids": torch.tensor(batch_ids, dtype=torch.long),
            "attention_mask": torch.tensor(batch_mask, dtype=torch.long),
        }
        if return_offsets_mapping:
            out["offset_mapping"] = batch_offsets
        return out


class _MergingCharTokenizer(_CharTokenizer):
    """Merges the first two subtask characters into one token when tokenized jointly."""

    def __call__(self, texts, add_special_tokens=True, max_length=None, return_offsets_mapping=False, **kwargs):
        if isinstance(texts, str):
            texts = [texts]
        batch_ids = []
        batch_mask = []
        batch_offsets = []
        for text in texts:
            ids = [1] if add_special_tokens else []
            offsets = [(0, 0)] if add_special_tokens else []
            i = 0
            while i < len(text):
                if i == 0 and add_special_tokens:
                    pass
                elif i > 0 and "Action: " in text:
                    boundary = text.index("Action: ") + len("Action: ")
                    if i == boundary and i + 1 < len(text):
                        ids.append(ord(text[i]) + ord(text[i + 1]))
                        offsets.append((i, i + 2))
                        i += 2
                        continue
                ids.append(ord(text[i]))
                offsets.append((i, i + 1))
                i += 1
            if max_length is not None:
                ids = ids[:max_length]
                offsets = offsets[:max_length]
            mask = [1] * len(ids)
            if max_length is not None and len(ids) < max_length:
                pad = max_length - len(ids)
                ids = ids + [0] * pad
                mask = mask + [0] * pad
                offsets = offsets + [(0, 0)] * pad
            batch_ids.append(ids)
            batch_mask.append(mask)
            batch_offsets.append(offsets)
        out = {
            "input_ids": torch.tensor(batch_ids, dtype=torch.long),
            "attention_mask": torch.tensor(batch_mask, dtype=torch.long),
        }
        if return_offsets_mapping:
            out["offset_mapping"] = batch_offsets
        return out


def _tokenizer_step_without_hf(tokenizer=None) -> Pi05SubtaskTokenizerProcessorStep:
    step = object.__new__(Pi05SubtaskTokenizerProcessorStep)
    step.tokenizer_name = "mock"
    step.max_length = 128
    step.task_key = "task"
    step.subtask_key = SUBTASK
    step.enable_subtask_loss = True
    step.padding_side = "right"
    step.padding = "max_length"
    step.input_tokenizer = tokenizer or _CharTokenizer()
    return step


def test_pi05_config_subtask_defaults():
    config = PI05Config()
    assert config.enable_subtask_loss is False
    assert config.subtask_loss_weight == 1.0
    assert config.subtask_loss_warmup_steps == 0
    assert config.subtask_scheduled_sampling_prob == 0.0
    assert config.subtask_train_mode == "joint"
    assert config.hierarchical_inference is False
    assert config.max_subtask_tokens == 32
    assert config.subtask_inference is True
    assert config.subtask_key == SUBTASK
    assert config.subtask_decode_use_cache is True
    assert config.subtask_decode_temperature == 0.0
    assert config.subtask_candidate_match == "postprocess"


def test_effective_subtask_weight_ramp():
    config = PI05Config(
        enable_subtask_loss=True,
        subtask_loss_weight=1.0,
        subtask_loss_warmup_steps=10,
        subtask_loss_ramp_steps=10,
    )
    policy = PI05Policy.__new__(PI05Policy)
    policy.config = config
    policy._train_step = 5
    assert policy._effective_subtask_weight() == 0.0
    policy._train_step = 15
    assert policy._effective_subtask_weight() == 0.5
    policy._train_step = 25
    assert policy._effective_subtask_weight() == 1.0


def test_subtask_decode_utils_sampling_and_postprocess():
    from lerobot.policies.pi05.subtask_decode_utils import map_to_nearest_candidate, sample_next_token

    logits = torch.zeros(1, 4)
    logits[0, 2] = 10.0
    assert sample_next_token(logits, temperature=0.0).item() == 2

    candidates = ["open the box", "pick up the block"]
    assert map_to_nearest_candidate("open box", candidates) == "open the box"
    assert map_to_nearest_candidate("open the box", candidates) == "open the box"


def test_subtask_processor_builds_loss_mask():
    step = _tokenizer_step_without_hf()
    prefix = "Task: box the block, State: 0 1 2;\nAction: "
    subtask = "open the box"
    full = prefix + subtask + "\n"
    tokenized = step.input_tokenizer(full, max_length=step.max_length, return_offsets_mapping=True)
    ids_list = tokenized["input_ids"][0].tolist()
    attn_list = tokenized["attention_mask"][0].tolist()
    _ar_mask, loss_mask = step._build_training_masks(prefix, subtask, ids_list, attn_list)

    prefix_char_end = len(prefix)
    offsets = step._get_token_char_offsets(full)
    for idx, on in enumerate(loss_mask):
        if not on:
            continue
        start, end = offsets[idx]
        assert start >= prefix_char_end or end > prefix_char_end
    assert any(loss_mask)


def test_subtask_processor_builds_loss_mask_with_bpe_boundary_merge():
    step = _tokenizer_step_without_hf(_MergingCharTokenizer())
    prefix = "Task: box the block, State: 0 1 2;\nAction: "
    subtask = "open the box"
    full = prefix + subtask + "\n"
    tokenized = step.input_tokenizer(full, max_length=step.max_length, return_offsets_mapping=True)
    ids_list = tokenized["input_ids"][0].tolist()
    attn_list = tokenized["attention_mask"][0].tolist()
    _ar_mask, loss_mask = step._build_training_masks(prefix, subtask, ids_list, attn_list)

    separate_prefix_len = len(step.input_tokenizer(prefix, add_special_tokens=True)["input_ids"][0])
    offset_prefix_len = sum(1 for start, end in step._get_token_char_offsets(full) if end <= len(prefix))
    assert separate_prefix_len != offset_prefix_len
    assert any(loss_mask)


def test_subtask_processor_requires_subtask_during_training():
    step = _tokenizer_step_without_hf()
    transition = {
        TransitionKey.OBSERVATION: {OBS_STATE: torch.zeros(6)},
        TransitionKey.ACTION: torch.zeros(7),
        TransitionKey.COMPLEMENTARY_DATA: {
            "task": ["Task: box the block, State: 0 1 2 3 4 5;\nAction: "],
        },
    }
    with pytest.raises(ValueError, match="subtask"):
        step(transition)


def test_subtask_processor_training_transition():
    step = _tokenizer_step_without_hf()
    transition = {
        TransitionKey.OBSERVATION: {OBS_STATE: torch.zeros(6)},
        TransitionKey.ACTION: torch.zeros(7),
        TransitionKey.COMPLEMENTARY_DATA: {
            "task": ["Task: box the block, State: 0 1 2 3 4 5;\nAction: "],
            SUBTASK: ["open the box"],
        },
    }
    out = step(transition)
    obs = out[TransitionKey.OBSERVATION]
    assert OBS_LANGUAGE_TOKENS in obs
    assert OBS_LANGUAGE_TOKEN_LOSS_MASK in obs
    assert obs[OBS_LANGUAGE_TOKEN_LOSS_MASK].any()


def test_compute_subtask_loss_per_sample():
    from types import SimpleNamespace

    vocab_size = 64
    num_lang = 10
    hidden_dim = 16
    model = SimpleNamespace(
        paligemma_with_expert=SimpleNamespace(
            paligemma=SimpleNamespace(lm_head=nn.Linear(hidden_dim, vocab_size, bias=False))
        )
    )

    prefix_out = torch.randn(2, 20, hidden_dim)
    tokens = torch.randint(1, vocab_size, (2, num_lang))
    masks = torch.ones(2, num_lang, dtype=torch.bool)
    token_loss_mask = torch.zeros(2, num_lang, dtype=torch.bool)
    token_loss_mask[0, 5:8] = True
    token_loss_mask[1, 3:6] = True

    per_sample = PI05Pytorch._compute_subtask_loss(model, prefix_out, tokens, masks, token_loss_mask)
    assert per_sample.shape == (2,)
    assert (per_sample > 0).all()


def test_pi05_forward_rejects_empty_subtask_mask():
    config = PI05Config(
        enable_subtask_loss=True, chunk_size=4, n_action_steps=4, max_action_dim=7, max_state_dim=6
    )
    config.input_features = {OBS_STATE: PolicyFeature(type=FeatureType.STATE, shape=(6,))}
    config.output_features = {ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(7,))}

    policy = PI05Policy.__new__(PI05Policy)
    policy.config = config

    batch = {
        OBS_LANGUAGE_TOKENS: torch.zeros(1, 8, dtype=torch.long),
        OBS_LANGUAGE_ATTENTION_MASK: torch.ones(1, 8, dtype=torch.bool),
        OBS_LANGUAGE_TOKEN_LOSS_MASK: torch.zeros(1, 8, dtype=torch.bool),
        ACTION: torch.zeros(1, 4, 7),
    }
    with pytest.raises(ValueError, match="empty subtask loss mask"):
        policy.forward(batch)


def test_complementary_keys_include_subtask():
    assert SUBTASK in _COMPLEMENTARY_KEYS


def test_batch_processor_adds_subtask_batch_dim():
    step = AddBatchDimensionComplementaryDataStep()
    transition = {
        TransitionKey.COMPLEMENTARY_DATA: {SUBTASK: "open the box", "task": "box the block"},
    }
    out = step(transition)
    assert out[TransitionKey.COMPLEMENTARY_DATA][SUBTASK] == ["open the box"]


def test_subtask_column_feature_and_validate_frame():
    features = {
        "observation.state": {"dtype": "float32", "shape": (6,), "names": None},
        SUBTASK: subtask_column_feature(),
    }
    frame = {
        "task": "box the block",
        "observation.state": np.zeros(6, dtype=np.float32),
        SUBTASK: "open the box",
    }
    validate_frame(frame, features)


def test_generate_subtask_tokens_writes_into_pad_slots():
    """AR decode must fill pad slots when input is max_length-padded (not cat past max_len)."""
    from types import SimpleNamespace

    hidden_dim = 16
    vocab_size = 128
    num_image_tokens = 4
    seq_len = 32
    prefix_valid_len = 10
    max_steps = 2
    predicted_token_id = 99

    config = PI05Config(
        enable_subtask_loss=False,
        tokenizer_max_length=seq_len,
        max_subtask_tokens=max_steps,
        subtask_decode_use_cache=False,
    )
    model = PI05Pytorch.__new__(PI05Pytorch)
    model.config = config
    model._paligemma_tokenizer = None

    lm_head = nn.Linear(hidden_dim, vocab_size, bias=False)
    with torch.no_grad():
        lm_head.weight.zero_()
        lm_head.weight[predicted_token_id] = 10.0

    total_prefix_len = num_image_tokens + seq_len
    embed_image_calls = {"count": 0}

    def _mock_embed_images(images, img_masks):
        embed_image_calls["count"] += 1
        return (
            torch.randn(bsize, num_image_tokens, hidden_dim),
            torch.ones(bsize, num_image_tokens, dtype=torch.bool),
        )

    def _mock_assemble(image_embs, image_pad_masks, tokens, masks, lang_att_masks=None):
        lang_len = tokens.shape[1]
        total = num_image_tokens + lang_len
        return (
            torch.randn(bsize, total, hidden_dim),
            torch.ones(bsize, total, dtype=torch.bool),
            torch.zeros(bsize, total, dtype=torch.bool),
            num_image_tokens,
        )

    def _mock_forward_prefix_lm(prefix_embs, prefix_pad_masks, prefix_att_masks, **kwargs):
        seq_len_local = prefix_pad_masks.shape[1]
        if kwargs.get("incremental"):
            out = torch.ones(bsize, 1, hidden_dim)
        else:
            out = torch.zeros(bsize, seq_len_local, hidden_dim)
            out[:, -1, :] = 1.0
        past = {} if kwargs.get("use_cache") else None
        return out, past

    bsize = 1
    model.paligemma_with_expert = SimpleNamespace(
        paligemma=SimpleNamespace(lm_head=lm_head),
        embed_language_tokens=lambda t: torch.randn(bsize, t.shape[1], hidden_dim),
    )

    model._embed_images = _mock_embed_images
    model._assemble_prefix_embs = _mock_assemble
    model._forward_prefix_lm = _mock_forward_prefix_lm
    model._prepare_attention_masks_4d = lambda att_2d_masks: att_2d_masks.unsqueeze(1)

    tokens = torch.zeros(bsize, seq_len, dtype=torch.long)
    tokens[0, :prefix_valid_len] = torch.arange(1, prefix_valid_len + 1)
    masks = torch.zeros(bsize, seq_len, dtype=torch.bool)
    masks[0, :prefix_valid_len] = True

    images = [torch.zeros(bsize, 3, 224, 224)]
    img_masks = [torch.ones(bsize, dtype=torch.bool)]

    out_tokens, out_masks, _subtask_text, lang_att_masks, prefix_cache = model.generate_subtask_tokens(
        images, img_masks, tokens, masks, max_steps=max_steps
    )

    assert embed_image_calls["count"] == 1
    assert prefix_cache is None

    assert out_tokens.shape == (bsize, seq_len)
    assert out_masks[0, prefix_valid_len]
    assert out_masks[0, prefix_valid_len + 1]
    assert (out_tokens[0, prefix_valid_len : prefix_valid_len + max_steps] == predicted_token_id).all()
    assert lang_att_masks[0, :prefix_valid_len].sum() == 0
    assert lang_att_masks[0, prefix_valid_len : prefix_valid_len + max_steps].sum() == max_steps
