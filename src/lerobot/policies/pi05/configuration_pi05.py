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

from dataclasses import dataclass, field

from lerobot.configs import FeatureType, NormalizationMode, PolicyFeature, PreTrainedConfig
from lerobot.optim import AdamWConfig, CosineDecayWithWarmupSchedulerConfig
from lerobot.utils.constants import ACTION, OBS_IMAGES, OBS_STATE

from ..rtc.configuration_rtc import RTCConfig

DEFAULT_IMAGE_SIZE = 224


@PreTrainedConfig.register_subclass("pi05")
@dataclass
class PI05Config(PreTrainedConfig):
    paligemma_variant: str = "gemma_2b"
    action_expert_variant: str = "gemma_300m"
    dtype: str = "float32"  # Options: "bfloat16", "float32"

    n_obs_steps: int = 1
    chunk_size: int = 50  # Number of action steps to predict, in openpi called "action_horizon"
    n_action_steps: int = 50  # Number of action steps to execute

    # Shorter state and action vectors will be padded to these dimensions
    max_state_dim: int = 32
    max_action_dim: int = 32

    # Flow matching parameters: see openpi `PI0Pytorch`
    num_inference_steps: int = 10
    time_sampling_beta_alpha: float = 1.5
    time_sampling_beta_beta: float = 1.0
    time_sampling_scale: float = 0.999
    time_sampling_offset: float = 0.001
    min_period: float = 4e-3
    max_period: float = 4.0

    # Relative actions: converts absolute actions to relative (relative to state).
    use_relative_actions: bool = False
    # Joint names to exclude from relative (kept absolute). Empty list = all dims relative.
    relative_exclude_joints: list[str] = field(default_factory=lambda: ["gripper"])
    # Populated at runtime from dataset metadata by make_policy.
    action_feature_names: list[str] | None = None

    # Real-Time Chunking (RTC) configuration
    rtc_config: RTCConfig | None = None

    image_resolution: tuple[int, int] = (
        DEFAULT_IMAGE_SIZE,
        DEFAULT_IMAGE_SIZE,
    )  # see openpi `preprocessing_pytorch.py`

    # Add empty images. Used to add empty cameras when no image features are present.
    empty_cameras: int = 0

    tokenizer_max_length: int = 200  # see openpi `__post_init__`

    # Subtask auxiliary loss (VLM lm_head CE on subtask tokens, then action flow matching).
    enable_subtask_loss: bool = False
    subtask_loss_weight: float = 1.0
    subtask_loss_warmup_steps: int = 0
    subtask_loss_ramp_steps: int = 0
    max_subtask_tokens: int = 32
    subtask_inference: bool = True
    subtask_key: str = "subtask"
    # Cache image embeddings and KV during subtask AR decode; reuse prefix KV for action phase.
    subtask_decode_use_cache: bool = True
    # Inference decoding: temperature=0 keeps greedy argmax (legacy behaviour).
    subtask_decode_temperature: float = 0.0
    subtask_decode_top_p: float = 1.0
    subtask_decode_top_k: int = 0
    # Fixed subtask strings for post-processing ("postprocess") or constrained decode.
    subtask_candidates: list[str] | None = None
    subtask_candidate_match: str = "constrained"  # "constrained" | "postprocess" | "none"
    # Scheduled sampling: replace GT subtask tokens in the action prefix with model predictions.
    subtask_scheduled_sampling_prob: float = 0.0
    subtask_scheduled_sampling_warmup_steps: int = 0
    subtask_scheduled_sampling_ramp_steps: int = 0
    subtask_scheduled_sampling_max_prob: float | None = None
    # Training mode: "joint" | "subtask_only" | "action_only"
    subtask_train_mode: str = "joint"
    # Use Pi05SubtaskTokenizerProcessorStep at inference without subtask CE (hierarchical decode).
    hierarchical_inference: bool = False
    # Optional lower LR for VLM language tower when enable_subtask_loss (requires pi05-adamw optimizer).
    optimizer_lr_language: float | None = None
    # Stop action-expert flow-matching gradients from updating the VLM backbone (KI paper Eq. 5-6).
    # ``None`` auto-enables when ``enable_subtask_loss=True``; set explicitly to override.
    enable_knowledge_insulation: bool | None = None
    # Inverse-frequency frame sampling for subtask labels (requires dataset ``subtask`` column).
    balance_subtask_sampling: bool = False
    # Inverse-frequency episode sampling across ``task_index`` values.
    balance_task_sampling: bool = False
    # Near phase boundaries, supervise ``{curr} | Next: {next}`` without rewriting on-disk labels.
    # Outside the band, text stays ``{curr}``. Last-phase next is the episode's first phase (cyclic).
    subtask_predict_next_at_boundary: bool = False
    subtask_boundary_frames: int = 8

    normalization_mapping: dict[str, NormalizationMode] = field(
        default_factory=lambda: {
            "VISUAL": NormalizationMode.IDENTITY,
            "STATE": NormalizationMode.QUANTILES,  # Pi0.5 uses quantiles for state
            "ACTION": NormalizationMode.QUANTILES,  # Pi0.5 uses quantiles for action
        }
    )

    # Training settings
    gradient_checkpointing: bool = False  # Enable gradient checkpointing for memory optimization
    compile_model: bool = False  # Whether to use torch.compile for model optimization
    compile_mode: str = "max-autotune"  # Torch compile mode
    device: str | None = None  # Device to use for the model (None = auto-detect)

    # Finetuning settings
    freeze_vision_encoder: bool = False  # Freeze only the vision encoder
    train_expert_only: bool = False  # Freeze entire VLM, train only action expert and projections

    # Optimizer settings: see openpi `AdamW`
    optimizer_lr: float = 2.5e-5  # see openpi `CosineDecaySchedule: peak_lr`
    optimizer_betas: tuple[float, float] = (0.9, 0.95)
    optimizer_eps: float = 1e-8
    optimizer_weight_decay: float = 0.01
    optimizer_grad_clip_norm: float = 1.0

    # Scheduler settings: see openpi `CosineDecaySchedule`
    # Note: These will auto-scale if --steps < scheduler_decay_steps
    # For example, --steps=3000 will scale warmup to 100 and decay to 3000
    scheduler_warmup_steps: int = 1_000
    scheduler_decay_steps: int = 30_000
    scheduler_decay_lr: float = 2.5e-6

    def __post_init__(self):
        super().__post_init__()

        # Validate configuration
        if self.n_action_steps > self.chunk_size:
            raise ValueError(
                f"n_action_steps ({self.n_action_steps}) cannot be greater than chunk_size ({self.chunk_size})"
            )

        if self.paligemma_variant not in ["gemma_300m", "gemma_2b"]:
            raise ValueError(f"Invalid paligemma_variant: {self.paligemma_variant}")

        if self.action_expert_variant not in ["gemma_300m", "gemma_2b"]:
            raise ValueError(f"Invalid action_expert_variant: {self.action_expert_variant}")

        if self.dtype not in ["bfloat16", "float32"]:
            raise ValueError(f"Invalid dtype: {self.dtype}")

        if self.subtask_train_mode not in ("joint", "subtask_only", "action_only"):
            raise ValueError(
                f"Invalid subtask_train_mode: {self.subtask_train_mode}. "
                "Expected 'joint', 'subtask_only', or 'action_only'."
            )
        if self.subtask_candidate_match not in ("constrained", "postprocess", "none"):
            raise ValueError(
                f"Invalid subtask_candidate_match: {self.subtask_candidate_match}. "
                "Expected 'constrained', 'postprocess', or 'none'."
            )
        if self.subtask_scheduled_sampling_prob < 0.0 or self.subtask_scheduled_sampling_prob > 1.0:
            raise ValueError(
                f"subtask_scheduled_sampling_prob must be in [0, 1], got {self.subtask_scheduled_sampling_prob}"
            )
        max_prob = self.subtask_scheduled_sampling_max_prob
        if max_prob is not None and (max_prob < 0.0 or max_prob > 1.0):
            raise ValueError(f"subtask_scheduled_sampling_max_prob must be in [0, 1], got {max_prob}")
        if self.enable_subtask_loss and self.train_expert_only:
            raise ValueError(
                "enable_subtask_loss=True with train_expert_only=True freezes the VLM; "
                "subtask CE cannot update language weights. Set train_expert_only=False."
            )
        if self.enable_knowledge_insulation is None:
            self.enable_knowledge_insulation = self.enable_subtask_loss
        if self.subtask_predict_next_at_boundary and not self.enable_subtask_loss:
            raise ValueError(
                "subtask_predict_next_at_boundary=True requires enable_subtask_loss=True "
                "(boundary next text is supervised by the subtask CE loss)."
            )
        if self.subtask_predict_next_at_boundary and self.subtask_boundary_frames < 1:
            raise ValueError(
                f"subtask_boundary_frames must be >= 1, got {self.subtask_boundary_frames}"
            )

    def validate_features(self) -> None:
        """Validate and set up input/output features."""
        for i in range(self.empty_cameras):
            key = OBS_IMAGES + f".empty_camera_{i}"
            empty_camera = PolicyFeature(
                type=FeatureType.VISUAL,
                shape=(3, *self.image_resolution),  # Use configured image resolution
            )
            self.input_features[key] = empty_camera

        if OBS_STATE not in self.input_features:
            state_feature = PolicyFeature(
                type=FeatureType.STATE,
                shape=(self.max_state_dim,),  # Padded to max_state_dim
            )
            self.input_features[OBS_STATE] = state_feature

        if ACTION not in self.output_features:
            action_feature = PolicyFeature(
                type=FeatureType.ACTION,
                shape=(self.max_action_dim,),  # Padded to max_action_dim
            )
            self.output_features[ACTION] = action_feature

    def get_optimizer_preset(self) -> AdamWConfig:
        from lerobot.optim import PI05AdamWConfig

        # Subtask+KI: grouped AdamW (foreach=False) so VLM moments can be pre-inited safely.
        if self.enable_subtask_loss:
            language_lr = (
                self.optimizer_lr_language if self.optimizer_lr_language is not None else self.optimizer_lr
            )
            return PI05AdamWConfig(
                lr=self.optimizer_lr,
                language_lr=language_lr,
                betas=self.optimizer_betas,
                eps=self.optimizer_eps,
                weight_decay=self.optimizer_weight_decay,
                grad_clip_norm=self.optimizer_grad_clip_norm,
            )
        return AdamWConfig(
            lr=self.optimizer_lr,
            betas=self.optimizer_betas,
            eps=self.optimizer_eps,
            weight_decay=self.optimizer_weight_decay,
            grad_clip_norm=self.optimizer_grad_clip_norm,
        )

    def get_scheduler_preset(self):
        return CosineDecayWithWarmupSchedulerConfig(
            peak_lr=self.optimizer_lr,
            decay_lr=self.scheduler_decay_lr,
            num_warmup_steps=self.scheduler_warmup_steps,
            num_decay_steps=self.scheduler_decay_steps,
        )

    @property
    def observation_delta_indices(self) -> None:
        return None

    @property
    def action_delta_indices(self) -> list:
        return list(range(self.chunk_size))

    @property
    def reward_delta_indices(self) -> None:
        return None
