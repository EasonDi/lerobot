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

"""Optional PI05 subtask logging during deploy inference."""

from __future__ import annotations

import logging

from lerobot.policies.pretrained import PreTrainedPolicy

logger = logging.getLogger(__name__)


class PredictedSubtaskLogger:
    """Rate-limited logger for ``policy.last_predicted_subtask`` during deploy."""

    def __init__(self, *, initial_burst: int = 8, log_every: int = 30) -> None:
        self._initial_burst = initial_burst
        self._log_every = max(log_every, 1)
        self._count = 0

    def maybe_log(self, policy: PreTrainedPolicy, *, task: str | None = None) -> str | None:
        predicted_subtask = getattr(policy, "last_predicted_subtask", None)
        if predicted_subtask is None:
            return None
        self._count += 1
        if self._count <= self._initial_burst or self._count % self._log_every == 0:
            logger.info(
                "Deploy predicted_subtask[n=%d] task=%r subtask=%r",
                self._count,
                task,
                predicted_subtask,
            )
        return predicted_subtask
