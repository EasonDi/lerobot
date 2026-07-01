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

from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch

from lerobot.configs import PipelineFeatureType, PolicyFeature
from lerobot.processor import (
    AbsoluteActionsProcessorStep,
    AddBatchDimensionProcessorStep,
    DeviceProcessorStep,
    NormalizerProcessorStep,
    PolicyAction,
    PolicyProcessorPipeline,
    ProcessorStep,
    ProcessorStepRegistry,
    RelativeActionsProcessorStep,
    RenameObservationsProcessorStep,
    TokenizerProcessorStep,
    UnnormalizerProcessorStep,
    policy_action_to_transition,
    transition_to_policy_action,
)
from lerobot.types import EnvTransition, TransitionKey
from lerobot.utils.constants import (
    OBS_LANGUAGE_ATTENTION_MASK,
    OBS_LANGUAGE_TOKEN_AR_MASK,
    OBS_LANGUAGE_TOKEN_LOSS_MASK,
    OBS_LANGUAGE_TOKENS,
    OBS_STATE,
    POLICY_POSTPROCESSOR_DEFAULT_NAME,
    POLICY_PREPROCESSOR_DEFAULT_NAME,
    SUBTASK,
)
from lerobot.utils.import_utils import _transformers_available

from .configuration_pi05 import PI05Config

if _transformers_available:
    from transformers import AutoTokenizer
else:
    AutoTokenizer = None


@ProcessorStepRegistry.register(name="pi05_prepare_state_tokenizer_processor_step")
@dataclass
class Pi05PrepareStateTokenizerProcessorStep(ProcessorStep):
    """
    Processor step to prepare the state and tokenize the language input.
    """

    max_state_dim: int = 32
    task_key: str = "task"

    def __call__(self, transition: EnvTransition) -> EnvTransition:
        transition = transition.copy()

        state = transition.get(TransitionKey.OBSERVATION, {}).get(OBS_STATE)
        if state is None:
            raise ValueError("State is required for PI05")
        tasks = transition.get(TransitionKey.COMPLEMENTARY_DATA, {}).get(self.task_key)
        if tasks is None:
            raise ValueError("No task found in complementary data")

        state = deepcopy(state)

        state_np = state.cpu().numpy()
        if state_np.ndim == 1:
            state_np = state_np[None, :]
        discretized_states = np.digitize(state_np, bins=np.linspace(-1, 1, 256 + 1)[:-1]) - 1

        full_prompts = []
        for i, task in enumerate(tasks):
            cleaned_text = task.strip().replace("_", " ").replace("\n", " ")
            state_str = " ".join(map(str, discretized_states[i]))
            full_prompt = f"Task: {cleaned_text}, State: {state_str};\nAction: "
            full_prompts.append(full_prompt)

        transition[TransitionKey.COMPLEMENTARY_DATA][self.task_key] = full_prompts
        return transition

    def transform_features(
        self, features: dict[PipelineFeatureType, dict[str, PolicyFeature]]
    ) -> dict[PipelineFeatureType, dict[str, PolicyFeature]]:
        return features


@ProcessorStepRegistry.register(name="pi05_subtask_tokenizer_processor_step")
@dataclass
class Pi05SubtaskTokenizerProcessorStep(ProcessorStep):
    """Tokenize pi05 prompts with optional subtask postfix and attention / loss masks."""

    tokenizer_name: str = "google/paligemma-3b-pt-224"
    max_length: int = 200
    task_key: str = "task"
    subtask_key: str = SUBTASK
    enable_subtask_loss: bool = False
    padding_side: str = "right"
    padding: str = "max_length"
    input_tokenizer: Any = field(default=None, init=False, repr=False)

    def __post_init__(self):
        if not _transformers_available:
            raise ImportError("transformers is required for Pi05SubtaskTokenizerProcessorStep")
        if AutoTokenizer is None:
            raise ImportError("AutoTokenizer is not available")
        self.input_tokenizer = AutoTokenizer.from_pretrained(self.tokenizer_name)

    def _tokenize_text(self, texts: list[str]) -> dict[str, torch.Tensor]:
        return self.input_tokenizer(
            texts,
            max_length=self.max_length,
            padding_side=self.padding_side,
            padding=self.padding,
            truncation=True,
            return_tensors="pt",
        )

    def _get_subtasks(self, transition: EnvTransition) -> list[str] | None:
        complementary_data = transition.get(TransitionKey.COMPLEMENTARY_DATA)
        if complementary_data is None:
            return None
        subtask = complementary_data.get(self.subtask_key)
        if subtask is None:
            return None
        if isinstance(subtask, str):
            return [subtask]
        if isinstance(subtask, list) and all(isinstance(t, str) for t in subtask):
            return subtask
        return None

    def _get_token_char_offsets(self, text: str) -> list[tuple[int, int]]:
        """Character spans per token for *text* (same truncation settings as batch tokenization)."""
        enc = self.input_tokenizer(
            text,
            add_special_tokens=True,
            truncation=True,
            max_length=self.max_length,
            return_offsets_mapping=True,
        )
        offsets = enc["offset_mapping"]
        if isinstance(offsets, torch.Tensor):
            return [(int(s), int(e)) for s, e in offsets.tolist()]
        if offsets and isinstance(offsets[0], (list, tuple)):
            return [(int(s), int(e)) for s, e in offsets[0]]
        return [(int(s), int(e)) for s, e in offsets]

    def _build_training_masks(
        self, prefix: str, subtask: str, input_ids: list[int], attention_mask: list[int]
    ) -> tuple[list[int], list[int]]:
        """Build AR / CE masks using character offsets (robust to BPE merge across prefix/subtask)."""
        full_text = prefix + subtask.strip() + "\n"
        prefix_char_end = len(prefix)
        subtask_char_end = len(full_text)
        offsets = self._get_token_char_offsets(full_text)

        seq_len = len(input_ids)
        ar_mask = [0] * seq_len
        loss_mask = [False] * seq_len
        for idx in range(seq_len):
            if attention_mask[idx] == 0:
                ar_mask[idx] = 0
                loss_mask[idx] = False
                continue
            if idx >= len(offsets):
                ar_mask[idx] = 1
                loss_mask[idx] = False
                continue

            start, end = offsets[idx]
            if start == end == 0 and idx == 0:
                ar_mask[idx] = 0
                loss_mask[idx] = False
                continue
            if end <= prefix_char_end:
                ar_mask[idx] = 0
                loss_mask[idx] = False
            else:
                ar_mask[idx] = 1
                if start >= prefix_char_end and start < subtask_char_end:
                    loss_mask[idx] = True
                elif start < prefix_char_end < end:
                    loss_mask[idx] = end > prefix_char_end
                else:
                    loss_mask[idx] = False
        return ar_mask, loss_mask

    def __call__(self, transition: EnvTransition) -> EnvTransition:
        transition = transition.copy()
        complementary_data = transition.get(TransitionKey.COMPLEMENTARY_DATA)
        if complementary_data is None:
            raise ValueError("Complementary data is required for Pi05SubtaskTokenizerProcessorStep")

        prefixes = complementary_data.get(self.task_key)
        if prefixes is None:
            raise ValueError("No task/prefix prompts found in complementary data")

        subtasks = self._get_subtasks(transition)
        has_action = transition.get(TransitionKey.ACTION) is not None
        if self.enable_subtask_loss and has_action and subtasks is None:
            raise ValueError(
                f"PI05 subtask training requires '{self.subtask_key}' in complementary data, "
                "but it was missing from this batch."
            )
        is_training_sample = self.enable_subtask_loss and subtasks is not None and has_action

        full_prompts: list[str] = []
        ar_masks_batch: list[list[int]] = []
        loss_masks_batch: list[list[bool]] = []

        for i, prefix in enumerate(prefixes):
            if is_training_sample:
                subtask_text = subtasks[i].strip()
                full_prompt = prefix + subtask_text + "\n"
                full_prompts.append(full_prompt)
            else:
                full_prompts.append(prefix)

        tokenized = self._tokenize_text(full_prompts)
        input_ids = tokenized["input_ids"]
        attention_mask = tokenized["attention_mask"]

        if is_training_sample:
            for i, prefix in enumerate(prefixes):
                ids_list = input_ids[i].tolist()
                attn_list = attention_mask[i].tolist()
                ar_mask, loss_mask = self._build_training_masks(
                    prefix, subtasks[i], ids_list, attn_list
                )
                ar_masks_batch.append(ar_mask)
                loss_masks_batch.append(loss_mask)
        else:
            zeros = [0] * self.max_length
            falses = [False] * self.max_length
            for _ in prefixes:
                ar_masks_batch.append(zeros)
                loss_masks_batch.append(falses)

        observation = dict(transition.get(TransitionKey.OBSERVATION) or {})
        observation[OBS_LANGUAGE_TOKENS] = input_ids
        observation[OBS_LANGUAGE_ATTENTION_MASK] = attention_mask.to(dtype=torch.bool)
        observation[OBS_LANGUAGE_TOKEN_AR_MASK] = torch.tensor(ar_masks_batch, dtype=torch.int32)
        observation[OBS_LANGUAGE_TOKEN_LOSS_MASK] = torch.tensor(loss_masks_batch, dtype=torch.bool)

        transition[TransitionKey.OBSERVATION] = observation
        return transition

    def transform_features(
        self, features: dict[PipelineFeatureType, dict[str, PolicyFeature]]
    ) -> dict[PipelineFeatureType, dict[str, PolicyFeature]]:
        return features


def make_pi05_pre_post_processors(
    config: PI05Config,
    dataset_stats: dict[str, dict[str, torch.Tensor]] | None = None,
) -> tuple[
    PolicyProcessorPipeline[dict[str, Any], dict[str, Any]],
    PolicyProcessorPipeline[PolicyAction, PolicyAction],
]:
    """
    Constructs pre-processor and post-processor pipelines for the PI05 policy.
    """

    relative_step = RelativeActionsProcessorStep(
        enabled=config.use_relative_actions,
        exclude_joints=getattr(config, "relative_exclude_joints", []),
        action_names=getattr(config, "action_feature_names", None),
    )

    if config.enable_subtask_loss or config.hierarchical_inference:
        tokenizer_step: ProcessorStep = Pi05SubtaskTokenizerProcessorStep(
            max_length=config.tokenizer_max_length,
            enable_subtask_loss=config.enable_subtask_loss,
            subtask_key=config.subtask_key,
        )
    else:
        tokenizer_step = TokenizerProcessorStep(
            tokenizer_name="google/paligemma-3b-pt-224",
            max_length=config.tokenizer_max_length,
            padding_side="right",
            padding="max_length",
        )

    input_steps: list[ProcessorStep] = [
        RenameObservationsProcessorStep(rename_map={}),
        AddBatchDimensionProcessorStep(),
        relative_step,
        NormalizerProcessorStep(
            features={**config.input_features, **config.output_features},
            norm_map=config.normalization_mapping,
            stats=dataset_stats,
        ),
        Pi05PrepareStateTokenizerProcessorStep(max_state_dim=config.max_state_dim),
        tokenizer_step,
        DeviceProcessorStep(device=config.device),
    ]

    output_steps: list[ProcessorStep] = [
        UnnormalizerProcessorStep(
            features=config.output_features, norm_map=config.normalization_mapping, stats=dataset_stats
        ),
        AbsoluteActionsProcessorStep(enabled=config.use_relative_actions, relative_step=relative_step),
        DeviceProcessorStep(device="cpu"),
    ]

    return (
        PolicyProcessorPipeline[dict[str, Any], dict[str, Any]](
            steps=input_steps,
            name=POLICY_PREPROCESSOR_DEFAULT_NAME,
        ),
        PolicyProcessorPipeline[PolicyAction, PolicyAction](
            steps=output_steps,
            name=POLICY_POSTPROCESSOR_DEFAULT_NAME,
            to_transition=policy_action_to_transition,
            to_output=transition_to_policy_action,
        ),
    )
