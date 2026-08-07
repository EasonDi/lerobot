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

    eos_token_id = 0

    def decode(self, token_ids, skip_special_tokens=True):
        if isinstance(token_ids, torch.Tensor):
            token_ids = token_ids.tolist()
        chars = []
        for token_id in token_ids:
            if skip_special_tokens and token_id in (0, 1):
                continue
            chars.append(chr(int(token_id)))
        return "".join(chars)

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
    assert config.subtask_candidate_match == "constrained"
    assert PI05Config().enable_knowledge_insulation is False


def test_pi05_config_auto_enables_ki_with_subtask():
    config = PI05Config(enable_subtask_loss=True)
    assert config.enable_knowledge_insulation is True


def test_pi05_config_rejects_train_expert_only_with_subtask():
    with pytest.raises(ValueError, match="train_expert_only"):
        PI05Config(enable_subtask_loss=True, train_expert_only=True)


def test_pi05_config_respects_explicit_ki_disable_with_subtask():
    config = PI05Config(enable_subtask_loss=True, enable_knowledge_insulation=False)
    assert config.enable_knowledge_insulation is False


def test_should_rebuild_pi05_processors_from_config():
    from lerobot.policies.pi05.subtask_config_utils import should_rebuild_pi05_processors_from_config

    base = PI05Config(pretrained_path="lerobot/pi05_base", enable_subtask_loss=True)
    assert should_rebuild_pi05_processors_from_config(base, resume=False) is True
    assert should_rebuild_pi05_processors_from_config(base, resume=True) is False

    plain = PI05Config(pretrained_path="lerobot/pi05_base", enable_subtask_loss=False)
    assert should_rebuild_pi05_processors_from_config(plain, resume=False) is False


def test_make_pi05_preprocessors_use_subtask_tokenizer_when_subtask_loss_enabled(monkeypatch):
    from lerobot.policies.pi05 import processor_pi05
    from lerobot.policies.pi05.processor_pi05 import (
        Pi05SubtaskTokenizerProcessorStep,
        make_pi05_pre_post_processors,
    )

    monkeypatch.setattr(
        processor_pi05.AutoTokenizer,
        "from_pretrained",
        lambda *_args, **_kwargs: object(),
    )

    config = PI05Config(enable_subtask_loss=True, tokenizer_max_length=128)
    preprocessor, _post = make_pi05_pre_post_processors(config, dataset_stats=None)
    assert any(isinstance(step, Pi05SubtaskTokenizerProcessorStep) for step in preprocessor.steps)


def test_effective_scheduled_sampling_prob_ramp():
    config = PI05Config(
        enable_subtask_loss=True,
        subtask_scheduled_sampling_prob=0.2,
        subtask_scheduled_sampling_max_prob=0.5,
        subtask_scheduled_sampling_warmup_steps=10,
        subtask_scheduled_sampling_ramp_steps=10,
    )
    policy = PI05Policy.__new__(PI05Policy)
    policy.config = config
    policy._train_step = 5
    assert policy._effective_scheduled_sampling_prob() == 0.0
    policy._train_step = 15
    assert policy._effective_scheduled_sampling_prob() == 0.25
    policy._train_step = 25
    assert policy._effective_scheduled_sampling_prob() == 0.5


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


def test_truncate_tokens_before_subtask():
    from lerobot.policies.pi05.subtask_decode_utils import truncate_tokens_before_subtask

    tokens = torch.tensor([[1, 2, 3, 4, 5, 0], [9, 8, 7, 6, 0, 0]])
    masks = torch.tensor([[True, True, True, True, True, False], [True, True, True, True, False, False]])
    loss = torch.tensor(
        [[False, False, True, True, True, False], [False, True, True, True, False, False]]
    )
    ar = torch.tensor([[0, 0, 1, 1, 1, 0], [0, 1, 1, 1, 0, 0]], dtype=torch.int32)

    out_t, out_m, out_ar = truncate_tokens_before_subtask(tokens, masks, loss, ar)
    assert out_t[0, :2].tolist() == [1, 2]
    assert out_t[0, 2:].tolist() == [0, 0, 0, 0]
    assert out_m[0].tolist() == [True, True, False, False, False, False]
    assert out_ar[0].tolist() == [0, 0, 0, 0, 0, 0]
    assert out_t[1, :1].tolist() == [9]
    assert out_m[1].tolist() == [True, False, False, False, False, False]


def test_scheduled_sampling_truncates_before_generate(monkeypatch):
    """SS must regenerate from Action: boundary, not append after GT subtask."""
    config = PI05Config(enable_subtask_loss=True, subtask_scheduled_sampling_prob=1.0)
    model = PI05Pytorch.__new__(PI05Pytorch)
    model.config = config
    model.training = True

    calls: list[tuple[torch.Tensor, torch.Tensor]] = []

    def _fake_generate(images, img_masks, tokens, masks, max_steps=None):
        calls.append((tokens.clone(), masks.clone()))
        return tokens, masks, "pred", torch.zeros_like(masks, dtype=torch.int32), None

    monkeypatch.setattr(model, "generate_subtask_tokens", _fake_generate)

    tokens = torch.tensor([[11, 12, 13, 14, 15, 0]])
    masks = torch.tensor([[True, True, True, True, True, False]])
    loss = torch.tensor([[False, False, True, True, True, False]])
    ar = torch.tensor([[0, 0, 1, 1, 1, 0]], dtype=torch.int32)

    out_tokens, out_masks, out_ar, applied = model._maybe_apply_scheduled_sampling(
        images=None,
        img_masks=None,
        tokens=tokens,
        masks=masks,
        token_ar_mask=ar,
        token_loss_mask=loss,
        scheduled_sampling_prob=1.0,
    )
    assert applied is True
    assert len(calls) == 1
    gen_tokens, gen_masks = calls[0]
    assert gen_tokens[0, :2].tolist() == [11, 12]
    assert gen_tokens[0, 2:].tolist() == [0, 0, 0, 0]
    assert gen_masks[0].tolist() == [True, True, False, False, False, False]
    assert out_tokens is gen_tokens or torch.equal(out_tokens, gen_tokens)
    assert out_masks.shape == masks.shape
    assert out_ar is not None


def test_boundary_next_subtask_cyclic_last_phase():
    from lerobot.policies.pi05.subtask_config_utils import (
        BoundaryNextSubtaskDataset,
        build_boundary_next_subtask_texts,
        split_current_and_next_subtask,
    )

    class _FakeHF:
        def __init__(self, rows: list[dict]):
            self._rows = rows
            self.column_names = list(rows[0].keys())

        def __len__(self):
            return len(self._rows)

        def __getitem__(self, index):
            return self._rows[int(index)]

    # Episode: AAA BBB — boundary_frames=2; last phase cycles Next to first phase "A".
    rows = []
    for frame_i, sub in enumerate(["A", "A", "A", "B", "B", "B"]):
        rows.append(
            {
                "episode_index": 0,
                "frame_index": frame_i,
                "index": 100 + frame_i,
                "subtask": sub,
            }
        )
    texts, boundary_cands = build_boundary_next_subtask_texts(
        _FakeHF(rows), subtask_key="subtask", boundary_frames=2
    )
    assert texts[100] == "A"  # dist to B = 3
    assert texts[101] == "A | Next: B"  # dist = 2
    assert texts[102] == "A | Next: B"  # dist = 1
    assert texts[103] == "B | Next: A"  # last phase, dist to end = 2
    assert texts[104] == "B | Next: A"
    assert texts[105] == "B | Next: A"  # dist = 0
    assert "A | Next: B" in boundary_cands
    assert "B | Next: A" in boundary_cands

    curr, nxt = split_current_and_next_subtask("B | Next: A")
    assert curr == "B" and nxt == "A"
    assert split_current_and_next_subtask("A") == ("A", None)

    class _Base:
        def __init__(self):
            self.meta = "meta"

        def __len__(self):
            return 1

        def __getitem__(self, _index):
            return {"index": torch.tensor(101), "subtask": "A", "other": 1}

    wrapped = BoundaryNextSubtaskDataset(_Base(), texts, subtask_key="subtask")
    item = wrapped[0]
    assert item["subtask"] == "A | Next: B"
    assert item["other"] == 1
    assert wrapped.meta == "meta"


def test_boundary_next_requires_subtask_loss():
    with pytest.raises(ValueError, match="enable_subtask_loss"):
        PI05Config(enable_subtask_loss=False, subtask_predict_next_at_boundary=True)


def test_scheduled_sampling_forward_skips_ce(monkeypatch):
    """``model.forward`` under SS only runs action joint; CE is via ``iter_backward_losses``."""
    config = PI05Config(
        enable_subtask_loss=True,
        subtask_scheduled_sampling_prob=1.0,
        chunk_size=2,
        n_action_steps=2,
        max_action_dim=4,
        max_state_dim=4,
    )
    model = PI05Pytorch.__new__(PI05Pytorch)
    model.config = config
    model.training = True
    model.gradient_checkpointing_enabled = True
    model._last_ss_applied = False

    bsize, lang_len = 1, 4
    tokens = torch.tensor([[11, 12, 13, 14]])
    masks = torch.ones(bsize, lang_len, dtype=torch.bool)
    loss_mask = torch.tensor([[False, False, True, True]])
    ar = torch.tensor([[0, 0, 1, 1]], dtype=torch.int32)
    pred_tokens = torch.tensor([[11, 12, 99, 98]])
    pred_masks = masks.clone()
    pred_ar = ar.clone()

    joint_calls: list[tuple] = []

    def _fake_joint(
        images,
        img_masks,
        tok,
        msk,
        token_ar_mask,
        suffix_embs,
        suffix_pad_masks,
        suffix_att_masks,
        adarms_cond,
        cached_images=None,
    ):
        joint_calls.append((tok.clone(), msk.clone()))
        return torch.zeros(bsize, lang_len, 8), torch.zeros(bsize, config.chunk_size, 8)

    monkeypatch.setattr(
        model, "_maybe_apply_scheduled_sampling", lambda *_a, **_k: (pred_tokens, pred_masks, pred_ar, True)
    )
    monkeypatch.setattr(model, "_forward_joint_prefix_suffix", _fake_joint)
    monkeypatch.setattr(
        model,
        "_embed_images",
        lambda *_a, **_k: (torch.zeros(bsize, 1, 8), torch.ones(bsize, 1, dtype=torch.bool)),
    )
    monkeypatch.setattr(
        model,
        "embed_suffix",
        lambda *_a, **_k: (
            torch.zeros(bsize, config.chunk_size, 8),
            torch.ones(bsize, config.chunk_size, dtype=torch.bool),
            torch.zeros(bsize, config.chunk_size),
            torch.zeros(bsize, 8),
        ),
    )
    monkeypatch.setattr(model, "_apply_checkpoint", lambda func, *a, **k: func(*a, **k))
    monkeypatch.setattr(
        model,
        "_apply_action_out_proj",
        lambda suffix: torch.zeros_like(suffix[..., : config.max_action_dim]),
    )

    images = [torch.zeros(bsize, 3, 8, 8)]
    img_masks = [torch.ones(bsize, dtype=torch.bool)]
    actions = torch.zeros(bsize, config.chunk_size, config.max_action_dim)

    action_loss, subtask_loss = model.forward(
        images,
        img_masks,
        tokens,
        masks,
        actions,
        torch.zeros_like(actions),
        torch.zeros(bsize),
        token_ar_mask=ar,
        token_loss_mask=loss_mask,
        scheduled_sampling_prob=1.0,
        compute_subtask_ce=True,
    )

    assert subtask_loss is None
    assert action_loss.shape[0] == bsize
    assert model._last_ss_applied is True
    assert len(joint_calls) == 1
    assert torch.equal(joint_calls[0][0], pred_tokens)


def test_scheduled_sampling_skips_ce_when_disabled(monkeypatch):
    """When compute_subtask_ce=False, SS should only run the action joint."""
    config = PI05Config(
        enable_subtask_loss=True,
        subtask_scheduled_sampling_prob=1.0,
        chunk_size=2,
        n_action_steps=2,
        max_action_dim=4,
        max_state_dim=4,
    )
    model = PI05Pytorch.__new__(PI05Pytorch)
    model.config = config
    model.training = True
    model.gradient_checkpointing_enabled = False
    model._last_ss_applied = False

    bsize = 1
    tokens = torch.tensor([[11, 12, 13, 14]])
    masks = torch.ones(bsize, 4, dtype=torch.bool)
    loss_mask = torch.tensor([[False, False, True, True]])
    ar = torch.tensor([[0, 0, 1, 1]], dtype=torch.int32)
    pred_tokens = torch.tensor([[11, 12, 99, 98]])

    monkeypatch.setattr(
        model,
        "_maybe_apply_scheduled_sampling",
        lambda *_a, **_k: (pred_tokens, masks.clone(), ar.clone(), True),
    )
    monkeypatch.setattr(
        model,
        "_forward_prefix_for_subtask_ce",
        lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("CE should be skipped")),
    )
    joint_calls = []

    def _fake_joint(*args, **kwargs):
        joint_calls.append(args[2])
        return torch.zeros(bsize, 4, 8), torch.zeros(bsize, config.chunk_size, 8)

    monkeypatch.setattr(model, "_forward_joint_prefix_suffix", _fake_joint)
    monkeypatch.setattr(
        model,
        "embed_suffix",
        lambda *_a, **_k: (
            torch.zeros(bsize, config.chunk_size, 8),
            torch.ones(bsize, config.chunk_size, dtype=torch.bool),
            torch.zeros(bsize, config.chunk_size),
            torch.zeros(bsize, 8),
        ),
    )
    monkeypatch.setattr(model, "_apply_checkpoint", lambda func, *a, **k: func(*a, **k))
    monkeypatch.setattr(
        model,
        "_apply_action_out_proj",
        lambda suffix: torch.zeros(bsize, config.chunk_size, config.max_action_dim),
    )

    action_loss, subtask_loss = model.forward(
        [torch.zeros(bsize, 3, 8, 8)],
        [torch.ones(bsize, dtype=torch.bool)],
        tokens,
        masks,
        torch.zeros(bsize, config.chunk_size, config.max_action_dim),
        torch.zeros(bsize, config.chunk_size, config.max_action_dim),
        torch.zeros(bsize),
        token_ar_mask=ar,
        token_loss_mask=loss_mask,
        scheduled_sampling_prob=1.0,
        compute_subtask_ce=False,
    )
    assert subtask_loss is None
    assert len(joint_calls) == 1
    assert torch.equal(joint_calls[0], pred_tokens)
    assert action_loss.shape[0] == bsize


def test_validate_pi05_subtask_dataset_requires_column():
    from types import SimpleNamespace

    from lerobot.policies.pi05.subtask_config_utils import validate_pi05_subtask_dataset

    cfg = PI05Config(enable_subtask_loss=True)
    meta = SimpleNamespace(features={"observation.state": {}, "action": {}})
    with pytest.raises(ValueError, match="subtask"):
        validate_pi05_subtask_dataset(cfg, meta)

    meta_ok = SimpleNamespace(features={"subtask": {}, "observation.state": {}})
    validate_pi05_subtask_dataset(cfg, meta_ok)


def test_normalize_token_offset_mapping_single_and_batch():
    from lerobot.policies.pi05.subtask_decode_utils import normalize_token_offset_mapping

    single = [(0, 0), (0, 12), (12, 18)]
    assert normalize_token_offset_mapping(single) == single

    batched = [[(0, 0), (0, 12), (12, 18)]]
    assert normalize_token_offset_mapping(batched) == single

    tensor = torch.tensor([[0, 0], [0, 12], [12, 18]])
    assert normalize_token_offset_mapping(tensor) == single


def test_subtask_processor_get_token_char_offsets_single_sequence_format():
    from lerobot.policies.pi05.processor_pi05 import Pi05SubtaskTokenizerProcessorStep

    step = Pi05SubtaskTokenizerProcessorStep.__new__(Pi05SubtaskTokenizerProcessorStep)
    step.max_length = 128

    class _OffsetTokenizer:
        def __call__(self, text, **kwargs):
            assert kwargs.get("return_offsets_mapping") is True
            return {"offset_mapping": [(0, 0), (0, len(text)), (len(text), len(text))]}

    step.input_tokenizer = _OffsetTokenizer()
    offsets = step._get_token_char_offsets("Task: demo;\nAction: open\n")
    assert offsets[1] == (0, len("Task: demo;\nAction: open\n"))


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
    model = object.__new__(PI05Pytorch)
    model.paligemma_with_expert = SimpleNamespace(
        paligemma=SimpleNamespace(lm_head=nn.Linear(hidden_dim, vocab_size, bias=False))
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


def test_compute_subtask_loss_aligns_fp32_hidden_to_bf16_lm_head():
    from types import SimpleNamespace

    vocab_size = 64
    num_lang = 10
    hidden_dim = 16
    lm_head = nn.Linear(hidden_dim, vocab_size, bias=False).to(torch.bfloat16)
    model = object.__new__(PI05Pytorch)
    model.paligemma_with_expert = SimpleNamespace(paligemma=SimpleNamespace(lm_head=lm_head))

    prefix_out = torch.randn(2, 20, hidden_dim, dtype=torch.float32)
    tokens = torch.randint(1, vocab_size, (2, num_lang))
    masks = torch.ones(2, num_lang, dtype=torch.bool)
    token_loss_mask = torch.zeros(2, num_lang, dtype=torch.bool)
    token_loss_mask[0, 5:8] = True
    token_loss_mask[1, 3:6] = True

    per_sample = PI05Pytorch._compute_subtask_loss(model, prefix_out, tokens, masks, token_loss_mask)
    assert per_sample.shape == (2,)
    assert per_sample.dtype == torch.float32
    assert (per_sample > 0).all()


def test_apply_lm_head_returns_float_logits_for_bf16_weights():
    from types import SimpleNamespace

    hidden_dim = 16
    vocab_size = 32
    lm_head = nn.Linear(hidden_dim, vocab_size, bias=False).to(torch.bfloat16)
    model = object.__new__(PI05Pytorch)
    model.paligemma_with_expert = SimpleNamespace(paligemma=SimpleNamespace(lm_head=lm_head))

    hidden = torch.randn(3, 5, hidden_dim, dtype=torch.float32)
    logits = model._apply_lm_head(hidden)
    assert logits.dtype == torch.float32
    assert logits.shape == (3, 5, vocab_size)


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


def test_subtask_constrained_decoder_char_tokenizer():
    from lerobot.policies.pi05.subtask_decode_utils import (
        SubtaskConstrainedDecoder,
        build_subtask_constrained_decoder,
        subtask_suffix_token_ids,
    )

    tokenizer = _CharTokenizer()
    prefix = "Task: box, State: 0;\nAction: "
    candidates = ["open", "pick"]
    decoder = build_subtask_constrained_decoder(prefix, candidates, tokenizer)
    assert decoder is not None
    assert decoder.candidates == candidates
    assert decoder.allowed_next_tokens([]) == sorted({ord("o"), ord("p")})
    assert decoder.allowed_next_tokens([ord("o")]) == [ord("p")]
    assert decoder.is_complete([ord("o"), ord("p"), ord("e"), ord("n")])
    assert not decoder.is_complete([ord("o"), ord("p")])

    open_suffix = subtask_suffix_token_ids(prefix, "open", tokenizer)
    assert open_suffix == [ord(c) for c in "open"]


def test_generate_subtask_tokens_constrained_decode():
    """Constrained decode must pick a candidate subtask from the fixed vocab."""
    from types import SimpleNamespace

    hidden_dim = 16
    vocab_size = 256
    num_image_tokens = 4
    seq_len = 64
    prefix_text = "Task: box, State: 0;\nAction: "
    candidates = ["open", "pick"]
    tokenizer = _CharTokenizer()
    prefix_ids = tokenizer(prefix_text, add_special_tokens=True)["input_ids"][0].tolist()
    prefix_valid_len = len(prefix_ids)

    config = PI05Config(
        enable_subtask_loss=False,
        tokenizer_max_length=seq_len,
        max_subtask_tokens=16,
        subtask_decode_use_cache=False,
        subtask_candidates=candidates,
        subtask_candidate_match="constrained",
    )
    model = PI05Pytorch.__new__(PI05Pytorch)
    model.config = config
    model._paligemma_tokenizer = tokenizer

    open_suffix = [ord(c) for c in "open"]
    target_token_id = open_suffix[0]

    lm_head = nn.Linear(hidden_dim, vocab_size, bias=False)
    with torch.no_grad():
        lm_head.weight.zero_()
        lm_head.weight[target_token_id] = 10.0
        lm_head.weight[ord("x")] = 20.0  # would win without constraint

    bsize = 1

    def _mock_embed_images(images, img_masks):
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
        return out, {}

    model.paligemma_with_expert = SimpleNamespace(
        paligemma=SimpleNamespace(lm_head=lm_head),
        embed_language_tokens=lambda t: torch.randn(bsize, t.shape[1], hidden_dim),
    )
    model._embed_images = _mock_embed_images
    model._assemble_prefix_embs = _mock_assemble
    model._forward_prefix_lm = _mock_forward_prefix_lm
    model._prepare_attention_masks_4d = lambda att_2d_masks: att_2d_masks.unsqueeze(1)

    tokens = torch.zeros(bsize, seq_len, dtype=torch.long)
    tokens[0, :prefix_valid_len] = torch.tensor(prefix_ids)
    masks = torch.zeros(bsize, seq_len, dtype=torch.bool)
    masks[0, :prefix_valid_len] = True

    out_tokens, out_masks, subtask_text, _lang_att, _cache = model.generate_subtask_tokens(
        [torch.zeros(bsize, 3, 224, 224)],
        [torch.ones(bsize, dtype=torch.bool)],
        tokens,
        masks,
        max_steps=len(open_suffix),
    )

    assert subtask_text == "open"
    generated = out_tokens[0, prefix_valid_len : prefix_valid_len + len(open_suffix)].tolist()
    assert generated == open_suffix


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


def test_assemble_prefix_embs_aligns_fp32_images_with_bf16_language():
    """OpenPI keeps vision activations in fp32 while language embeddings use bf16."""
    from types import SimpleNamespace

    fake_pwe = SimpleNamespace(
        paligemma=SimpleNamespace(
            model=SimpleNamespace(
                language_model=SimpleNamespace(
                    layers=[
                        SimpleNamespace(
                            self_attn=SimpleNamespace(
                                q_proj=SimpleNamespace(weight=torch.zeros(1, dtype=torch.bfloat16))
                            )
                        )
                    ]
                )
            )
        ),
        embed_language_tokens=lambda tokens: torch.randn(
            tokens.shape[0], tokens.shape[1], 8, dtype=torch.bfloat16
        ),
    )

    model = object.__new__(PI05Pytorch)
    model.paligemma_with_expert = fake_pwe
    model._apply_checkpoint = lambda func, *args, **kwargs: func(*args, **kwargs)

    bsize, num_img, hidden = 2, 4, 8
    image_embs = torch.randn(bsize, num_img, hidden, dtype=torch.float32)
    image_pad_masks = torch.ones(bsize, num_img, dtype=torch.bool)
    tokens = torch.zeros(bsize, 3, dtype=torch.long)
    masks = torch.ones(bsize, 3, dtype=torch.bool)

    embs, _pad_masks, _att_masks, num_image_tokens = model._assemble_prefix_embs(
        image_embs, image_pad_masks, tokens, masks
    )

    assert embs.dtype == torch.bfloat16
    assert image_embs.dtype == torch.float32
    assert num_image_tokens == num_img


def test_pigemma_rmsnorm_adaptive_dense_accepts_bf16_cond_with_fp32_weights():
    """AdaRMS dense is kept in float32; cond may arrive as bf16 from upstream casts."""
    from lerobot.policies.pi_gemma import PiGemmaRMSNorm

    norm = PiGemmaRMSNorm(dim=1024, cond_dim=1024)
    norm.dense.weight.data = norm.dense.weight.data.to(torch.float32)
    norm.dense.bias.data = norm.dense.bias.data.to(torch.float32)

    x = torch.randn(2, 4, 1024, dtype=torch.bfloat16)
    cond = torch.randn(2, 1024, dtype=torch.bfloat16)

    out, gate = norm(x, cond=cond)
    assert out.dtype == torch.bfloat16
    assert gate is not None
    assert gate.dtype == torch.bfloat16


def _fake_gc_modules():
    """Minimal stand-ins for paligemma/expert GC flags."""

    class _Flag:
        def __init__(self, enabled: bool = True):
            self.gradient_checkpointing = enabled

    return _Flag(True), _Flag(True), _Flag(True)


def test_without_gradient_checkpointing_restores_flags():
    lm, vt, expert = _fake_gc_modules()
    model = PI05Pytorch.__new__(PI05Pytorch)
    model.gradient_checkpointing_enabled = True
    model.paligemma_with_expert = type(
        "PWE",
        (),
        {
            "paligemma": type(
                "PG",
                (),
                {"model": type("M", (), {"language_model": lm, "vision_tower": vt})()},
            )(),
            "gemma_expert": type("GE", (), {"model": expert})(),
        },
    )()

    with model._without_gradient_checkpointing():
        assert model.gradient_checkpointing_enabled is False
        assert lm.gradient_checkpointing is False
        assert vt.gradient_checkpointing is False
        assert expert.gradient_checkpointing is False

    assert model.gradient_checkpointing_enabled is True
    assert lm.gradient_checkpointing is True
    assert vt.gradient_checkpointing is True
    assert expert.gradient_checkpointing is True


def test_ss_split_disables_gc_only_during_ce(monkeypatch):
    """CE yield runs with GC off; action joint runs after GC is restored."""
    config = PI05Config(
        enable_subtask_loss=True,
        subtask_loss_weight=1.0,
        subtask_scheduled_sampling_prob=1.0,
        chunk_size=2,
        n_action_steps=2,
        max_action_dim=4,
        max_state_dim=4,
        input_features={OBS_STATE: PolicyFeature(type=FeatureType.STATE, shape=(4,))},
        output_features={ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(4,))},
    )
    lm, vt, expert = _fake_gc_modules()
    model = PI05Pytorch.__new__(PI05Pytorch)
    model.config = config
    model.training = True
    model.gradient_checkpointing_enabled = True
    model._last_ss_applied = False
    model.paligemma_with_expert = type(
        "PWE",
        (),
        {
            "paligemma": type(
                "PG",
                (),
                {"model": type("M", (), {"language_model": lm, "vision_tower": vt})()},
            )(),
            "gemma_expert": type("GE", (), {"model": expert})(),
        },
    )()

    gc_during_ce: list[bool] = []
    gc_during_action: list[bool] = []
    bsize = 1
    tokens = torch.tensor([[11, 12, 13, 14]])
    masks = torch.ones(bsize, 4, dtype=torch.bool)
    loss_mask = torch.tensor([[False, False, True, True]])
    ar = torch.tensor([[0, 0, 1, 1]], dtype=torch.int32)
    pred = torch.tensor([[11, 12, 99, 98]])

    def _embed_images(*_a, **_k):
        gc_during_ce.append(model.gradient_checkpointing_enabled)
        return torch.zeros(bsize, 2, 8), torch.ones(bsize, 2, dtype=torch.bool)

    def _prefix_ce(*_a, **_k):
        gc_during_ce.append(model.gradient_checkpointing_enabled)
        return torch.zeros(bsize, 4, 8, requires_grad=True)

    def _joint(*_a, **_k):
        gc_during_action.append(model.gradient_checkpointing_enabled)
        return torch.zeros(bsize, 4, 8), torch.zeros(bsize, config.chunk_size, 8, requires_grad=True)

    monkeypatch.setattr(model, "_embed_images", _embed_images)
    monkeypatch.setattr(model, "_forward_prefix_for_subtask_ce", _prefix_ce)
    monkeypatch.setattr(model, "_compute_subtask_loss", lambda *_a, **_k: torch.zeros(bsize, requires_grad=True))
    monkeypatch.setattr(
        model, "_maybe_apply_scheduled_sampling", lambda *_a, **_k: (pred, masks.clone(), ar.clone(), True)
    )
    monkeypatch.setattr(model, "_forward_joint_prefix_suffix", _joint)
    monkeypatch.setattr(
        model,
        "embed_suffix",
        lambda *_a, **_k: (
            torch.zeros(bsize, config.chunk_size, 8, requires_grad=True),
            torch.ones(bsize, config.chunk_size, dtype=torch.bool),
            torch.zeros(bsize, config.chunk_size),
            torch.zeros(bsize, 8),
        ),
    )
    monkeypatch.setattr(model, "_apply_checkpoint", lambda func, *a, **k: func(*a, **k))
    monkeypatch.setattr(
        model,
        "_apply_action_out_proj",
        lambda suffix: torch.zeros(bsize, config.chunk_size, config.max_action_dim, requires_grad=True),
    )

    from types import SimpleNamespace

    def _prepare(batch):
        return (
            tokens,
            masks,
            ar,
            loss_mask,
            [torch.zeros(bsize, 3, 8, 8)],
            [torch.ones(bsize, dtype=torch.bool)],
            torch.zeros(bsize, config.chunk_size, config.max_action_dim),
            torch.zeros(bsize, config.chunk_size, config.max_action_dim),
            torch.zeros(bsize),
        )

    policy = SimpleNamespace(
        config=config,
        model=model,
        training=True,
        _train_step=0,
        _prepare_subtask_batch=_prepare,
        _effective_subtask_weight=lambda: 1.0,
        _effective_scheduled_sampling_prob=lambda: 1.0,
    )

    terms = []
    for term, meta in PI05Policy.iter_backward_losses(policy, {}):
        term.backward(retain_graph=False)
        terms.append(meta)

    assert len(terms) == 2
    assert terms[0].get("partial") is True
    assert terms[1].get("ss_split_backward") is True
    assert gc_during_ce and all(flag is False for flag in gc_during_ce)
    assert gc_during_action and all(flag is True for flag in gc_during_action)
    assert model.gradient_checkpointing_enabled is True


def test_dual_backward_safe_when_first_pass_skips_checkpoint():
    """Mirrors SS split: first backward without checkpoint, second with nested checkpoint."""

    class Tower(nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = nn.Linear(4, 4)

        def forward(self, x):
            def layer(h):
                return self.lin(h)

            # Inner non-reentrant checkpoint (joint path style).
            return torch.utils.checkpoint.checkpoint(layer, x, use_reentrant=False, preserve_rng_state=False)

    tower = Tower()
    x = torch.randn(2, 4, requires_grad=True)

    # Pass 1: no checkpoint (CE-style).
    ce = tower.lin(x).pow(2).mean()
    ce.backward()

    # Pass 2: outer + inner checkpoint (action joint style) — must not raise.
    def outer(h):
        return tower(h)

    y = torch.utils.checkpoint.checkpoint(
        outer, x.detach().requires_grad_(True), use_reentrant=False, preserve_rng_state=False
    )
    y.pow(2).mean().backward()
