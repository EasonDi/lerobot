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

"""Multiprocess sync inference: chunk FIFO in a spawn child (ACT-style sequential play)."""

from __future__ import annotations

import logging
import multiprocessing
import queue
from contextlib import nullcontext
from copy import copy
from typing import Any

import torch

from lerobot.policies.pretrained import PreTrainedPolicy
from lerobot.policies.utils import make_robot_action, prepare_observation_for_inference
from lerobot.processor import PolicyProcessorPipeline

from .base import InferenceEngine
from .subtask_logging import PredictedSubtaskLogger

logger = logging.getLogger(__name__)
_SUBTASK_LOGGER = PredictedSubtaskLogger()
_RESET = "__reset__"


def _multiprocessing_context() -> multiprocessing.context.BaseContext:
    return multiprocessing.get_context("spawn")


def _reorder(
    action_1d: torch.Tensor, dataset_features: dict, ordered_action_keys: list[str]
) -> torch.Tensor:
    action_dict = make_robot_action(action_1d, dataset_features)
    return torch.tensor([action_dict[k] for k in ordered_action_keys])


def _postprocess_chunk(actions: torch.Tensor, postprocessor: PolicyProcessorPipeline) -> torch.Tensor:
    """``(B, T, D)`` → ``(T, D)`` on CPU."""
    try:
        processed = postprocessor(actions)
        if processed.ndim == 3:
            processed = processed.squeeze(0)
        elif processed.ndim == 1:
            processed = processed.unsqueeze(0)
        return processed.detach().cpu()
    except Exception:
        steps = [
            postprocessor(actions[:, i, :]).squeeze(0).detach().cpu()
            for i in range(actions.shape[1])
        ]
        return torch.stack(steps, dim=0)


def _sync_worker(
    obs_queue: Any,
    action_queue: Any,
    busy: Any,
    pending: Any,
    policy: PreTrainedPolicy,
    preprocessor: PolicyProcessorPipeline,
    postprocessor: PolicyProcessorPipeline,
    dataset_features: dict,
    ordered_action_keys: list[str],
    task: str,
    robot_type: str,
    device,
) -> None:
    use_chunk = getattr(policy.config, "temporal_ensemble_coeff", None) is None

    def clear_busy() -> None:
        with busy.get_lock():
            busy.value = False

    def put(action: torch.Tensor) -> None:
        action_queue.put(action)
        with pending.get_lock():
            pending.value = int(pending.value) + 1

    while True:
        frame = obs_queue.get()
        if frame is None:
            clear_busy()
            break
        if frame == _RESET:
            try:
                policy.reset()
                preprocessor.reset()
                postprocessor.reset()
            except Exception as e:
                logger.warning("MultiprocessSync[reset_err] exc=%r", e)
            clear_busy()
            continue
        try:
            observation = copy(frame)
            amp = (
                torch.autocast(device_type=device.type)
                if device.type == "cuda" and policy.config.use_amp
                else nullcontext()
            )
            with torch.inference_mode(), amp:
                observation = prepare_observation_for_inference(
                    observation, device, task, robot_type
                )
                observation = preprocessor(observation)
                if use_chunk:
                    actions = policy.predict_action_chunk(observation)
                    n = getattr(policy.config, "n_action_steps", None) or actions.shape[1]
                    n = max(1, min(int(n), actions.shape[1]))
                    actions = actions[:, :n]
                    _SUBTASK_LOGGER.maybe_log(policy, task=task)
                    for step in _postprocess_chunk(actions, postprocessor):
                        put(_reorder(step, dataset_features, ordered_action_keys))
                else:
                    action = postprocessor(policy.select_action(observation))
                    _SUBTASK_LOGGER.maybe_log(policy, task=task)
                    put(_reorder(action.squeeze(0).cpu(), dataset_features, ordered_action_keys))
        except Exception as e:
            logger.warning("MultiprocessSync[inference_err] exc=%r", e)
        finally:
            clear_busy()


class MultiprocessSyncInferenceEngine(InferenceEngine):
    """Spawn-process sync: ``predict_action_chunk`` → FIFO; refill only when empty and idle."""

    def __init__(
        self,
        policy: PreTrainedPolicy,
        preprocessor: PolicyProcessorPipeline,
        postprocessor: PolicyProcessorPipeline,
        dataset_features: dict,
        ordered_action_keys: list[str],
        task: str,
        device: str | None,
        robot_type: str,
    ) -> None:
        self._policy = policy
        self._preprocessor = preprocessor
        self._postprocessor = postprocessor
        self._dataset_features = dataset_features
        self._ordered_action_keys = ordered_action_keys
        self._task = task
        self._device = torch.device(device or "cpu")
        self._robot_type = robot_type
        self._n_action_steps = max(1, int(getattr(policy.config, "n_action_steps", None) or 50))

        self._mp_ctx: multiprocessing.context.BaseContext | None = None
        self._obs_queue: Any = None
        self._action_queue: Any = None
        self._busy: Any = None
        self._pending: Any = None
        self._process: multiprocessing.Process | None = None

        logger.info(
            "MultiprocessSyncInferenceEngine initialized (device=%s, n_action_steps=%d)",
            self._device,
            self._n_action_steps,
        )

    def _pending_count(self) -> int:
        if self._pending is None:
            return 0
        with self._pending.get_lock():
            return int(self._pending.value)

    def _set_pending(self, value: int) -> None:
        if self._pending is None:
            return
        with self._pending.get_lock():
            self._pending.value = max(0, int(value))

    def _is_busy(self) -> bool:
        if self._busy is None:
            return False
        with self._busy.get_lock():
            return bool(self._busy.value)

    def _set_busy(self, busy: bool) -> None:
        if self._busy is None:
            return
        with self._busy.get_lock():
            self._busy.value = busy

    def needs_observation(self) -> bool:
        """True when the FIFO is empty and no inference is in flight."""
        return not self._is_busy() and self._pending_count() == 0

    def start(self) -> None:
        self._mp_ctx = _multiprocessing_context()
        self._obs_queue = self._mp_ctx.Queue(1)
        self._action_queue = self._mp_ctx.Queue(max(2, self._n_action_steps * 2))
        self._busy = self._mp_ctx.Value("b", False)
        self._pending = self._mp_ctx.Value("i", 0)
        self._process = self._mp_ctx.Process(
            target=_sync_worker,
            kwargs=dict(
                obs_queue=self._obs_queue,
                action_queue=self._action_queue,
                busy=self._busy,
                pending=self._pending,
                policy=self._policy,
                preprocessor=self._preprocessor,
                postprocessor=self._postprocessor,
                dataset_features=self._dataset_features,
                ordered_action_keys=self._ordered_action_keys,
                task=self._task,
                robot_type=self._robot_type,
                device=self._device,
            ),
            daemon=True,
        )
        self._process.start()
        logger.info("MultiprocessSyncInferenceEngine subprocess started")

    def stop(self) -> None:
        if self._obs_queue is not None:
            try:
                self._obs_queue.put(None)
            except Exception:
                pass
        if self._process is not None and self._process.is_alive():
            self._process.join(timeout=5.0)
            if self._process.is_alive():
                logger.warning("MultiprocessSync inference subprocess did not exit within 5s")
        self._process = None
        self._drain()
        self._set_busy(False)
        self._set_pending(0)
        self._obs_queue = self._action_queue = self._busy = self._pending = None
        logger.info("MultiprocessSyncInferenceEngine stopped")

    def reset(self) -> None:
        self._drain()
        self._policy.reset()
        self._preprocessor.reset()
        self._postprocessor.reset()
        if self._obs_queue is None:
            self._set_busy(False)
            return
        try:
            self._obs_queue.get_nowait()
        except queue.Empty:
            pass
        try:
            self._obs_queue.put_nowait(_RESET)
        except queue.Full:
            logger.warning("MultiprocessSync reset sentinel dropped (obs queue full)")
            self._set_busy(False)

    def enqueue_observation(self, obs_frame: dict) -> bool:
        if self._obs_queue is None or self._is_busy():
            return False
        try:
            self._obs_queue.put_nowait(obs_frame)
        except queue.Full:
            return False
        self._set_busy(True)
        return True

    def pop_action(self) -> torch.Tensor | None:
        if self._action_queue is None:
            return None
        try:
            action = self._action_queue.get_nowait()
        except queue.Empty:
            return None
        with self._pending.get_lock():
            self._pending.value = max(0, int(self._pending.value) - 1)
        return action.clone() if isinstance(action, torch.Tensor) else action

    def get_action(self, obs_frame: dict | None) -> torch.Tensor | None:
        if obs_frame is not None and self.needs_observation():
            self.enqueue_observation(obs_frame)
        return self.pop_action()

    def _drain(self) -> None:
        if self._action_queue is not None:
            while True:
                try:
                    self._action_queue.get_nowait()
                except queue.Empty:
                    break
        self._set_pending(0)
