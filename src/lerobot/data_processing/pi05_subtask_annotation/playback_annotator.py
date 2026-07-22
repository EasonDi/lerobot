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

"""OpenCV playback UI for manual PI05 subtask annotation."""

from __future__ import annotations

import logging
import time

import cv2

from lerobot.utils.keyboard_input import is_headless

from .annotator_session import AnnotatorConfig, AnnotatorSession
from .episode_loader import frame_from_timeline_click, load_frame_cameras
from .ui_overlay import render_multicamera_overlay

logger = logging.getLogger(__name__)

WINDOW_NAME = "lerobot-annotate-subtask"


def _wait_ms(paused: bool, effective_fps: float) -> int:
    if paused:
        return 30
    return max(1, int(1000 / effective_fps))


def annotate_dataset_opencv(cfg: AnnotatorConfig) -> AnnotatorSession:
    if is_headless():
        raise RuntimeError(
            "Headless environment detected. Use --ui web for browser-based annotation, "
            "or run on a machine with a display for --ui opencv."
        )

    session = AnnotatorSession.create(cfg)
    if session.ep_dataset is None:
        logger.info("No episode loaded for annotation.")
        return session

    logger.info(
        "OpenCV annotator: %d episodes, cameras=%s, speed=%.2fx → %s",
        len(session.episode_indices),
        session.camera_keys,
        session.playback_speed,
        session.annotations_path,
    )

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    mouse_state = {"pending_frame": None}

    def _on_mouse(event, x, y, _flags, _userdata):
        if event != cv2.EVENT_LBUTTONDOWN or session.timeline_bar is None:
            return
        y0, y1, width = session.timeline_bar
        new_frame = frame_from_timeline_click(x, width, session.episode_length, bar_y0=y0, bar_y1=y1, click_y=y)
        if new_frame is not None:
            mouse_state["pending_frame"] = new_frame

    cv2.setMouseCallback(WINDOW_NAME, _on_mouse)

    try:
        quit_all = False
        while not quit_all:
            if session.ep_dataset is None:
                break

            episode_done = False
            while not episode_done and not quit_all:
                if mouse_state["pending_frame"] is not None:
                    session.set_frame(mouse_state["pending_frame"])
                    session.pause()
                    mouse_state["pending_frame"] = None

                assert session.ep_dataset is not None
                cameras = load_frame_cameras(session.ep_dataset, session.frame_index, session.camera_keys)
                overlay, timeline_bar = render_multicamera_overlay(
                    cameras,
                    episode_index=session.current_episode,
                    total_episodes=session.total_episodes,
                    frame_index=session.frame_index,
                    episode_length=session.episode_length,
                    dataset_fps=session.dataset_fps,
                    playback_speed=session.playback_speed,
                    task_text=session.task_text,
                    current_subtask=session.current_subtask(),
                    subtask_vocab=session.cfg.subtask_vocab,
                    transitions=session.transitions,
                    paused=not session.playing,
                )
                session.timeline_bar = timeline_bar
                cv2.imshow(WINDOW_NAME, overlay)
                key = cv2.waitKey(_wait_ms(not session.playing, session.effective_fps)) & 0xFF

                if key in (ord("q"), ord("Q"), 27):
                    quit_all = True
                    break
                if key in (ord("s"), ord("S")):
                    session.skip_and_next()
                    episode_done = True
                    break
                if key in (ord("b"), ord("B")):
                    msg = session.go_to_previous_episode()
                    logger.info(msg)
                    episode_done = True
                    break
                if key in (ord("n"), ord("N")):
                    msg = session.go_to_next_episode()
                    logger.info(msg)
                    episode_done = True
                    break
                if key in (ord("r"), ord("R")):
                    session.reset_episode()
                    continue
                if key in (ord("z"), ord("Z")):
                    session.undo()
                    continue
                if key in (13, 10):
                    session.save_and_next()
                    episode_done = True
                    break
                if key == ord(" "):
                    session.toggle_play()
                    continue
                if key in (ord("["),):
                    session.adjust_speed(-0.25)
                    continue
                if key in (ord("]"),):
                    session.adjust_speed(0.25)
                    continue
                if key in (ord("-"), ord("_")):
                    session.jump(-1)
                    continue
                if key in (ord("="), ord("+")):
                    session.jump(1)
                    continue
                if key in (81, 2, 2424832):
                    session.set_frame(session.frame_index - 1)
                    session.pause()
                    continue
                if key in (83, 3, 2555904):
                    session.set_frame(session.frame_index + 1)
                    session.pause()
                    continue
                if ord("1") <= key <= ord("9"):
                    session.apply_subtask(key - ord("1"))
                    continue

                if session.playing:
                    session.tick_frame()

            if quit_all:
                break
            time.sleep(0.01)
    finally:
        cv2.destroyWindow(WINDOW_NAME)

    return session
