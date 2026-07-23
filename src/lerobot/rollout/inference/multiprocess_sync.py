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

"""Multiprocess synchronous inference: policy runs in a spawn child process.

Action chunks are written to a FIFO consumed one step per control tick.  This
preserves the predicted trajectory order (unlike a latest-action overwrite),
which is required for smooth ACT / action-chunking deployment.
"""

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

_RESET_SENTINEL = "__reset__"


def _multiprocessing_context() -> multiprocessing.context.BaseContext:
    """Use spawn so the inference child is CUDA-safe after parent init."""
    return multiprocessing.get_context("spawn")


def _n_action_steps(policy: PreTrainedPolicy, chunk_len: int) -> int:
    configured = getattr(policy.config, "n_action_steps", None)
    if configured is None:
        return chunk_len
    return max(1, min(int(configured), chunk_len))


def _use_chunk_fifo(policy: PreTrainedPolicy) -> bool:
    """Temporal ensembling lives in ``select_action``; keep that path when enabled."""
    return getattr(policy.config, "temporal_ensemble_coeff", None) is None


def _reorder_action(
    action_1d: torch.Tensor,
    dataset_features: dict,
    ordered_action_keys: list[str],
) -> torch.Tensor:
    action_dict = make_robot_action(action_1d, dataset_features)
    return torch.tensor([action_dict[k] for k in ordered_action_keys])


def _postprocess_chunk(
    actions: torch.Tensor,
    postprocessor: PolicyProcessorPipeline,
) -> torch.Tensor:
    """Return ``(T, action_dim)`` on CPU from a ``(B, T, action_dim)`` chunk."""
    try:
        processed = postprocessor(actions)
        if isinstance(processed, dict):
            raise TypeError("Unexpected dict postprocessor output for action chunk")
        if processed.ndim == 3:
            processed = processed.squeeze(0)
        elif processed.ndim == 1:
            processed = processed.unsqueeze(0)
        return processed.detach().cpu()
    except Exception:
        # Some pipelines only accept a single step ``(B, D)``.
        steps = [
            postprocessor(actions[:, i, :]).squeeze(0).detach().cpu()
            for i in range(actions.shape[1])
        ]
        return torch.stack(steps, dim=0)


def _add_pending(pending_actions: Any, n: int) -> None:
    if n <= 0:
        return
    with pending_actions.get_lock():
        pending_actions.value = int(pending_actions.value) + n


def _sync_inference_worker(
    obs_queue: Any,
    action_queue: Any,
    inference_busy: Any,
    pending_actions: Any,
    policy: PreTrainedPolicy,
    preprocessor: PolicyProcessorPipeline,
    postprocessor: PolicyProcessorPipeline,
    dataset_features: dict,
    ordered_action_keys: list[str],
    task: str,
    robot_type: str,
    device,
) -> None:
    """Runs in the inference subprocess; pushes ordered action steps into a FIFO."""
    use_chunk = _use_chunk_fifo(policy)

    def _clear_busy() -> None:
        with inference_busy.get_lock():
            inference_busy.value = False

    def _put_action(action: torch.Tensor) -> None:
        action_queue.put(action)
        _add_pending(pending_actions, 1)

    while True:
        observation_frame = obs_queue.get()
        if observation_frame is None:
            _clear_busy()
            break
        if observation_frame is _RESET_SENTINEL or observation_frame == _RESET_SENTINEL:
            try:
                policy.reset()
                preprocessor.reset()
                postprocessor.reset()
            except Exception as e:
                logger.warning("MultiprocessSync[reset_err] exc=%r", e)
            _clear_busy()
            continue
        try:
            observation = copy(observation_frame)
            autocast_ctx = (
                torch.autocast(device_type=device.type)
                if device.type == "cuda" and policy.config.use_amp
                else nullcontext()
            )
            with torch.inference_mode(), autocast_ctx:
                observation = prepare_observation_for_inference(
                    observation, device, task, robot_type
                )
                observation = preprocessor(observation)
                if use_chunk:
                    try:
                        actions = policy.predict_action_chunk(observation)
                        n_steps = _n_action_steps(policy, actions.shape[1])
                        actions = actions[:, :n_steps]
                        _SUBTASK_LOGGER.maybe_log(policy, task=task)
                        processed = _postprocess_chunk(actions, postprocessor)
                        for step in processed:
                            _put_action(
                                _reorder_action(step, dataset_features, ordered_action_keys)
                            )
                        continue
                    except Exception as e:
                        logger.warning(
                            "MultiprocessSync[chunk_fallback] predict_action_chunk failed (%r); "
                            "using select_action",
                            e,
                        )

                action = policy.select_action(observation)
                action = postprocessor(action)
                _SUBTASK_LOGGER.maybe_log(policy, task=task)
            action_tensor = action.squeeze(0).cpu()
            _put_action(_reorder_action(action_tensor, dataset_features, ordered_action_keys))
        except Exception as e:
            logger.warning("MultiprocessSync[inference_err] exc=%r", e)
        finally:
            # Allow the next enqueue only after this chunk is fully written (or failed).
            _clear_busy()


class MultiprocessSyncInferenceEngine(InferenceEngine):
    """Synchronous inference in a dedicated spawn subprocess.

    The worker predicts an action chunk (or one ``select_action`` step) and
    appends steps to a FIFO.  The control loop pops one step per tick and only
    enqueues a new observation when the reliable ``pending_actions`` counter is
    at or below ``refill_threshold`` **and** no inference is in flight.

    ``pending_actions`` is used instead of ``Queue.qsize()`` (approximate across
    processes) so a false-empty reading cannot trigger a second chunk while
    leftover steps remain — that stack causes absolute-target rewind.

    Default ``refill_threshold=0`` matches sequential chunk execution
    (``act_no_rtc``).  ``inference_busy`` blocks a second enqueue while the
    worker still holds the previous observation.
    """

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
        refill_threshold: int | None = None,
    ) -> None:
        self._policy = policy
        self._preprocessor = preprocessor
        self._postprocessor = postprocessor
        self._dataset_features = dataset_features
        self._ordered_action_keys = ordered_action_keys
        self._task = task
        self._device = torch.device(device or "cpu")
        self._robot_type = robot_type

        n_steps = int(getattr(policy.config, "n_action_steps", None) or 50)
        self._n_action_steps = max(1, n_steps)
        # 0 = act-style sequential chunks (no overlap). Early refill needs RTC
        # or replace-not-append; bare append rewinds absolute joint targets.
        self._refill_threshold = (
            max(0, refill_threshold) if refill_threshold is not None else 0
        )

        self._mp_ctx: multiprocessing.context.BaseContext | None = None
        self._obs_queue: Any = None
        self._action_queue: Any = None
        self._inference_busy: Any = None
        self._pending_actions: Any = None
        self._inference_process: multiprocessing.Process | None = None

        logger.info(
            "MultiprocessSyncInferenceEngine initialized (device=%s, action_keys=%d, "
            "n_action_steps=%d, refill_threshold=%d, chunk_fifo=%s)",
            self._device,
            len(ordered_action_keys),
            self._n_action_steps,
            self._refill_threshold,
            _use_chunk_fifo(policy),
        )

    @property
    def refill_threshold(self) -> int:
        return self._refill_threshold

    def action_qsize(self) -> int:
        """Reliable count of actions still owed to the control loop."""
        return self.pending_actions()

    def pending_actions(self) -> int:
        if self._pending_actions is None:
            return 0
        with self._pending_actions.get_lock():
            return int(self._pending_actions.value)

    def _set_pending_actions(self, value: int) -> None:
        if self._pending_actions is None:
            return
        with self._pending_actions.get_lock():
            self._pending_actions.value = max(0, int(value))

    def _decrement_pending(self) -> None:
        if self._pending_actions is None:
            return
        with self._pending_actions.get_lock():
            self._pending_actions.value = max(0, int(self._pending_actions.value) - 1)

    def _is_inference_busy(self) -> bool:
        if self._inference_busy is None:
            return False
        with self._inference_busy.get_lock():
            return bool(self._inference_busy.value)

    def _set_inference_busy(self, busy: bool) -> None:
        if self._inference_busy is None:
            return
        with self._inference_busy.get_lock():
            self._inference_busy.value = busy

    def needs_observation(self) -> bool:
        """True when pending actions need refill and no inference request is in flight."""
        if self._is_inference_busy():
            return False
        return self.pending_actions() <= self._refill_threshold

    def start(self) -> None:
        """Spawn the inference subprocess."""
        self._mp_ctx = _multiprocessing_context()
        self._obs_queue = self._mp_ctx.Queue(1)
        # Cap at ~2 chunks so a stalled control loop cannot grow without bound.
        self._action_queue = self._mp_ctx.Queue(max(2, self._n_action_steps * 2))
        self._inference_busy = self._mp_ctx.Value("b", False)
        self._pending_actions = self._mp_ctx.Value("i", 0)

        self._inference_process = self._mp_ctx.Process(
            target=_sync_inference_worker,
            kwargs=dict(
                obs_queue=self._obs_queue,
                action_queue=self._action_queue,
                inference_busy=self._inference_busy,
                pending_actions=self._pending_actions,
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
        self._inference_process.start()
        logger.info("MultiprocessSyncInferenceEngine subprocess started")

    def stop(self) -> None:
        """Signal the inference subprocess to exit and join."""
        if self._obs_queue is not None:
            try:
                self._obs_queue.put(None)
            except Exception:
                pass
        if self._inference_process is not None and self._inference_process.is_alive():
            self._inference_process.join(timeout=5.0)
            if self._inference_process.is_alive():
                logger.warning("MultiprocessSync inference subprocess did not exit within 5s")
        self._inference_process = None
        self._drain_action_queue()
        self._set_inference_busy(False)
        self._set_pending_actions(0)
        self._obs_queue = None
        self._action_queue = None
        self._inference_busy = None
        self._pending_actions = None
        logger.info("MultiprocessSyncInferenceEngine stopped")

    def reset(self) -> None:
        """Clear the action FIFO and ask the child to reset policy/processors."""
        logger.info("Resetting multiprocess sync inference state")
        self._drain_action_queue()
        self._policy.reset()
        self._preprocessor.reset()
        self._postprocessor.reset()
        if self._obs_queue is None:
            self._set_inference_busy(False)
            return
        # Drop a pending obs so the reset sentinel is not blocked behind it.
        try:
            self._obs_queue.get_nowait()
        except queue.Empty:
            pass
        try:
            self._obs_queue.put_nowait(_RESET_SENTINEL)
        except queue.Full:
            logger.warning("MultiprocessSync reset sentinel dropped (obs queue full)")
            self._set_inference_busy(False)

    def enqueue_observation(self, obs_frame: dict) -> bool:
        """Offer one observation for inference. Returns whether it was accepted.

        Sets ``inference_busy`` immediately on accept so the control loop cannot
        enqueue a second obs while the worker is still running the first.
        """
        if self._obs_queue is None or self._is_inference_busy():
            return False
        try:
            self._obs_queue.put_nowait(obs_frame)
        except queue.Full:
            return False
        self._set_inference_busy(True)
        return True

    def pop_action(self) -> torch.Tensor | None:
        """Pop the next ordered action from the FIFO, or ``None`` if empty."""
        if self._action_queue is None:
            return None
        try:
            action = self._action_queue.get_nowait()
        except queue.Empty:
            return None
        self._decrement_pending()
        return action.clone() if isinstance(action, torch.Tensor) else action

    def get_action(self, obs_frame: dict | None) -> torch.Tensor | None:
        """Enqueue ``obs_frame`` when refill is needed, then pop one FIFO action."""
        if obs_frame is not None and self.needs_observation():
            self.enqueue_observation(obs_frame)
        return self.pop_action()

    def read_latest_action(self) -> torch.Tensor | None:
        """Pop the next FIFO action without enqueueing an observation.

        Name kept for call-site compatibility; behavior is FIFO pop, not overwrite.
        """
        return self.pop_action()

    def _drain_action_queue(self) -> None:
        if self._action_queue is None:
            self._set_pending_actions(0)
            return
        while True:
            try:
                self._action_queue.get_nowait()
            except queue.Empty:
                break
        self._set_pending_actions(0)
