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

from __future__ import annotations

import logging

from lerobot.rollout.inference.subtask_logging import PredictedSubtaskLogger


class _PolicyStub:
    last_predicted_subtask = "pick up block"


def test_predicted_subtask_logger_rate_limit(caplog):
    caplog.set_level(logging.INFO)
    subtask_logger = PredictedSubtaskLogger(initial_burst=2, log_every=3)
    policy = _PolicyStub()

    subtask_logger.maybe_log(policy, task="demo")
    subtask_logger.maybe_log(policy, task="demo")
    subtask_logger.maybe_log(policy, task="demo")
    subtask_logger.maybe_log(policy, task="demo")

    messages = [record.message for record in caplog.records if "predicted_subtask" in record.message]
    assert len(messages) == 3
    assert "pick up block" in messages[0]
