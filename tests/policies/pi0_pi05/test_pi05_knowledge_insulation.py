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

"""Unit tests for PI05 knowledge insulation (stop-gradient between VLM and action expert)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from lerobot.policies.pi05.configuration_pi05 import PI05Config
from lerobot.policies.pi05.modeling_pi05 import _joint_attention_with_insulation


class _MockSelfAttn(nn.Module):
    num_key_value_groups = 1
    head_dim = 8

    def __init__(self) -> None:
        super().__init__()
        self.scaling = self.head_dim**-0.5


def _make_joint_qkv(
    batch_size: int,
    prefix_len: int,
    suffix_len: int,
    num_heads: int = 2,
    head_dim: int = 8,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    total = prefix_len + suffix_len
    q = torch.randn(batch_size, num_heads, total, head_dim, requires_grad=True)
    k = torch.randn(batch_size, num_heads, total, head_dim, requires_grad=True)
    v = torch.randn(batch_size, num_heads, total, head_dim, requires_grad=True)
    return q, k, v


def test_pi05_config_knowledge_insulation_default():
    config = PI05Config()
    assert config.enable_knowledge_insulation is False


def test_pi05_config_auto_enables_ki_with_subtask():
    config = PI05Config(enable_subtask_loss=True)
    assert config.enable_knowledge_insulation is True


def test_pi05_config_respects_explicit_ki_disable_with_subtask():
    config = PI05Config(enable_subtask_loss=True, enable_knowledge_insulation=False)
    assert config.enable_knowledge_insulation is False


def test_joint_attention_insulation_blocks_backbone_grad_from_suffix():
    pytest.importorskip("transformers")
    prefix_len, suffix_len = 4, 3
    q, k, v = _make_joint_qkv(2, prefix_len, suffix_len)
    self_attn = _MockSelfAttn()

    out = _joint_attention_with_insulation(
        self_attn,
        q,
        k,
        v,
        attention_mask=None,
        scaling=self_attn.scaling,
        prefix_len=prefix_len,
    )
    suffix_out = out[:, prefix_len:, :]
    loss = suffix_out.pow(2).mean()
    loss.backward()

    assert k.grad is not None
    assert v.grad is not None
    assert torch.all(k.grad[:, :, :prefix_len] == 0)
    assert torch.all(v.grad[:, :, :prefix_len] == 0)
    assert not torch.all(k.grad[:, :, prefix_len:] == 0)
    assert not torch.all(v.grad[:, :, prefix_len:] == 0)


def test_knowledge_insulation_reduces_backbone_key_grad_vs_standard():
    """With KI enabled, suffix loss should not update prefix K/V; standard attention may."""
    pytest.importorskip("transformers")
    from transformers.models.gemma import modeling_gemma

    prefix_len, suffix_len = 4, 3
    self_attn = _MockSelfAttn()

    def _suffix_loss_from_attention(use_insulation: bool) -> tuple[torch.Tensor, torch.Tensor]:
        q, k, v = _make_joint_qkv(2, prefix_len, suffix_len)
        if use_insulation:
            att_output = _joint_attention_with_insulation(
                self_attn,
                q,
                k,
                v,
                attention_mask=None,
                scaling=self_attn.scaling,
                prefix_len=prefix_len,
            )
        else:
            att_output, _ = modeling_gemma.eager_attention_forward(
                self_attn,
                q,
                k,
                v,
                attention_mask=None,
                scaling=self_attn.scaling,
            )
            att_output = att_output.transpose(1, 2).contiguous()
        suffix_out = att_output[:, prefix_len:, :]
        loss = suffix_out.pow(2).mean()
        loss.backward()
        return k.grad, v.grad

    ki_k_grad, ki_v_grad = _suffix_loss_from_attention(use_insulation=True)
    assert ki_k_grad is not None and ki_v_grad is not None
    assert torch.all(ki_k_grad[:, :, :prefix_len] == 0)
    assert torch.all(ki_v_grad[:, :, :prefix_len] == 0)

    std_k_grad, _std_v_grad = _suffix_loss_from_attention(use_insulation=False)
    assert std_k_grad is not None
    backbone_grad_norm = std_k_grad[:, :, :prefix_len].abs().sum()
    ki_backbone_grad_norm = ki_k_grad[:, :, :prefix_len].abs().sum()
    assert backbone_grad_norm >= ki_backbone_grad_norm
