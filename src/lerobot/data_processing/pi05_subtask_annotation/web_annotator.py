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

"""Gradio web UI for PI05 subtask annotation."""

from __future__ import annotations

import atexit
import logging
import os
import threading
from contextlib import contextmanager
from dataclasses import dataclass

from lerobot.utils.import_utils import require_package

from .annotator_session import AnnotatorConfig, AnnotatorSession, MAX_PLAYBACK_SPEED, clamp_playback_speed
from .episode_loader import load_frame_cameras, short_camera_name

logger = logging.getLogger(__name__)

TICK_HZ = 30.0
TARGET_PLAYBACK_FPS = 30.0

_KEYBOARD_JS = """
() => {
  if (window.__lerobotSubtaskKeysInstalled) return;
  window.__lerobotSubtaskKeysInstalled = true;
  const click = (id) => {
    const el = document.getElementById(id);
    if (el) el.click();
  };
  const isTypingTarget = (el) => {
    if (!el) return false;
    if (el.isContentEditable) return true;
    const tag = el.tagName;
    if (tag === 'TEXTAREA' || tag === 'SELECT') return true;
    if (tag === 'INPUT') {
      const t = (el.type || 'text').toLowerCase();
      return ['text', 'number', 'search', 'password', 'email', 'url'].includes(t);
    }
    return false;
  };
  const onKey = (e) => {
    if (isTypingTarget(e.target)) return;
    if (e.key >= '1' && e.key <= '9') {
      click(`subtask-btn-${e.key}`);
      e.preventDefault();
      e.stopPropagation();
    } else if (e.key === ' ') {
      click('play-btn');
      e.preventDefault();
      e.stopPropagation();
    } else if (e.key === 'ArrowLeft') {
      click('step-back-btn');
      e.preventDefault();
      e.stopPropagation();
    } else if (e.key === 'ArrowRight') {
      click('step-fwd-btn');
      e.preventDefault();
      e.stopPropagation();
    } else if (e.key === 'z' || e.key === 'Z') {
      click('undo-btn');
      e.preventDefault();
      e.stopPropagation();
    } else if (e.key === 'Backspace') {
      click('prev-episode-btn');
      e.preventDefault();
      e.stopPropagation();
    } else if (e.key === 'PageDown') {
      click('next-episode-btn');
      e.preventDefault();
      e.stopPropagation();
    } else if (e.key === 'Enter') {
      click('save-btn');
      e.preventDefault();
      e.stopPropagation();
    }
  };
  window.addEventListener('keydown', onKey, true);
  const ensureRangeValue = (input) => {
    if (!input || input.type !== 'range') return;
    const min = input.min !== '' ? Number(input.min) : 0;
    const v = Number(input.value);
    if (input.value === '' || input.value == null || Number.isNaN(v)) {
      input.value = String(min);
    }
  };
  document.body.addEventListener('pointerup', (e) => {
    const range = e.target;
    if (!range || range.type !== 'range') return;
    ensureRangeValue(range);
    const frameRoot = document.getElementById('frame-slider');
    if (frameRoot && frameRoot.contains(range)) {
      const val = range.value || '0';
      const box = document.querySelector('#seek-value textarea, #seek-value input');
      const btn = document.getElementById('seek-btn');
      if (box && btn) {
        box.value = String(val);
        box.dispatchEvent(new Event('input', { bubbles: true }));
        btn.click();
      }
      return;
    }
    const speedRoot = document.getElementById('speed-slider');
    if (speedRoot && speedRoot.contains(range)) {
      const val = range.value || '1';
      const box = document.querySelector('#speed-value textarea, #speed-value input');
      const btn = document.getElementById('speed-apply-btn');
      if (box && btn) {
        box.value = String(val);
        box.dispatchEvent(new Event('input', { bubbles: true }));
        btn.click();
      }
    }
  }, true);
}
"""

_PROXY_ENV_KEYS = (
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "ALL_PROXY",
    "http_proxy",
    "https_proxy",
    "all_proxy",
)


@contextmanager
def _local_gradio_env():
    """Drop VPN/clash ``socks://`` proxies that break Gradio's httpx client on import."""
    removed: dict[str, str] = {}
    for key in _PROXY_ENV_KEYS:
        value = os.environ.get(key)
        if not value:
            continue
        lowered = value.lower()
        if "socks://" in lowered or "socks5://" in lowered:
            removed[key] = os.environ.pop(key)
    if removed:
        logger.info(
            "Temporarily unset SOCKS proxy env vars for local Gradio UI: %s",
            ", ".join(removed.keys()),
        )
    try:
        yield
    finally:
        os.environ.update(removed)


@dataclass
class WebLaunchConfig:
    server_name: str = "127.0.0.1"
    server_port: int = 7860
    share: bool = False


def _default_web_playback_speed(session: AnnotatorSession) -> float:
    requested = session.playback_speed
    if session.dataset_fps >= TARGET_PLAYBACK_FPS:
        return requested
    target_speed = min(MAX_PLAYBACK_SPEED, TARGET_PLAYBACK_FPS / session.dataset_fps)
    if requested == 1.0:
        return target_speed
    if requested > 1.0 and requested * session.dataset_fps < TARGET_PLAYBACK_FPS:
        return target_speed
    return requested


class SubtaskWebAnnotator:
    def __init__(self, session: AnnotatorSession):
        self.session = session
        self.session.playback_speed = _default_web_playback_speed(session)
        self._play_accum = 0.0
        self._session_lock = threading.RLock()
        self._cached_episode: int | None = None
        self._cached_frame: int | None = None
        self._cached_gallery: list | None = None
        atexit.register(self._save_draft_on_exit)

    def _save_draft_on_exit(self) -> None:
        try:
            with self._session_lock:
                self.session.save_draft()
        except Exception:
            logger.debug("Failed to save annotation draft on exit", exc_info=True)

    def _run_locked(self, fn, *args, **kwargs):
        with self._session_lock:
            return fn(*args, **kwargs)

    def _invalidate_frame_cache(self) -> None:
        self._cached_episode = None
        self._cached_frame = None
        self._cached_gallery = None

    def _load_gallery(self) -> list:
        session = self.session
        ep = session.current_episode
        frame = session.frame_index
        if self._cached_episode == ep and self._cached_frame == frame and self._cached_gallery is not None:
            return self._cached_gallery

        with self._session_lock:
            if (
                self._cached_episode == ep
                and self._cached_frame == frame
                and self._cached_gallery is not None
            ):
                return self._cached_gallery
            session.clamp_frame_index()
            frame = session.frame_index
            assert session.ep_dataset is not None
            cameras = load_frame_cameras(session.ep_dataset, frame, session.camera_keys)
            gallery = [(cameras[k], short_camera_name(k)) for k in session.camera_keys]
            self._cached_episode = ep
            self._cached_frame = frame
            self._cached_gallery = gallery
            return gallery

    def _refresh_outputs(self, status: str = ""):
        require_package("gradio", extra="annotate")
        import gradio as gr

        session = self.session
        if session.ep_dataset is None or session.episode_length == 0:
            return (
                [],
                gr.update(value=0, minimum=0, maximum=0, step=1),
                session.progress_text,
                "",
                session.timeline_html(),
                status or "No episodes left to annotate.",
            )

        session.clamp_frame_index()
        gallery = self._load_gallery()
        max_frame = max(int(session.episode_length) - 1, 0)
        frame_idx = min(max(int(session.frame_index), 0), max_frame)
        effective_fps = session.effective_fps

        return (
            gallery,
            gr.update(value=frame_idx, minimum=0, maximum=max_frame, step=1),
            session.progress_text,
            session.current_subtask(),
            session.timeline_html(),
            status
            or (
                f"Episode {session.current_episode} | {session.task_text[:200]} | "
                f"playback {effective_fps:.1f} fps ({session.playback_speed:.2f}x)"
            ),
        )

    def _tick_impl(self):
        require_package("gradio", extra="annotate")
        import gradio as gr

        session = self.session
        if not session.playing or session.ep_dataset is None:
            return gr.skip()

        self._play_accum += session.dataset_fps * session.playback_speed / TICK_HZ
        while self._play_accum >= 1.0 and session.frame_index < session.episode_length - 1:
            session.set_frame(session.frame_index + 1)
            self._play_accum -= 1.0
        if session.frame_index >= session.episode_length - 1:
            session.playing = False
        return self._refresh_outputs()

    def tick(self):
        return self._run_locked(self._tick_impl)

    def on_seek_frame(self, frame_raw: str | float | int | None):
        def _impl():
            try:
                frame = 0 if frame_raw in (None, "") else int(float(frame_raw))
            except (TypeError, ValueError):
                frame = self.session.frame_index
            self.session.set_frame(frame)
            self.session.pause()
            self._play_accum = 0.0
            return self._refresh_outputs()

        return self._run_locked(_impl)

    def on_toggle_play(self):
        def _impl():
            self.session.toggle_play()
            self._play_accum = 0.0
            return self._refresh_outputs()

        return self._run_locked(_impl)

    def on_speed(self, speed: float | str | None):
        def _impl():
            if speed is not None and speed != "":
                try:
                    self.session.playback_speed = clamp_playback_speed(float(speed))
                except (TypeError, ValueError):
                    pass
            return self._refresh_outputs()

        return self._run_locked(_impl)

    def on_subtask(self, index: int):
        def _impl():
            self.session.apply_subtask(index)
            return self._refresh_outputs(f"Set subtask [{index + 1}] at frame {self.session.frame_index}")

        return self._run_locked(_impl)

    def on_undo(self):
        def _impl():
            self.session.undo()
            return self._refresh_outputs("Undid last transition")

        return self._run_locked(_impl)

    def on_reset(self):
        def _impl():
            self.session.reset_episode()
            return self._refresh_outputs("Reset episode annotations")

        return self._run_locked(_impl)

    def on_jump_back(self):
        def _impl():
            self.session.jump(-1)
            return self._refresh_outputs()

        return self._run_locked(_impl)

    def on_jump_forward(self):
        def _impl():
            self.session.jump(1)
            return self._refresh_outputs()

        return self._run_locked(_impl)

    def on_step_back(self):
        def _impl():
            self.session.set_frame(self.session.frame_index - 1)
            self.session.pause()
            return self._refresh_outputs()

        return self._run_locked(_impl)

    def on_step_forward(self):
        def _impl():
            self.session.set_frame(self.session.frame_index + 1)
            self.session.pause()
            return self._refresh_outputs()

        return self._run_locked(_impl)

    def on_save(self):
        def _impl():
            if self.session.ep_dataset is None:
                return self._refresh_outputs("Nothing to save")
            self.session.pause()
            msg, _has_next = self.session.save_and_next()
            self._play_accum = 0.0
            self._invalidate_frame_cache()
            return self._refresh_outputs(msg)

        return self._run_locked(_impl)

    def on_skip(self):
        def _impl():
            if self.session.ep_dataset is None:
                return self._refresh_outputs("Nothing to skip")
            self.session.pause()
            msg, _has_next = self.session.skip_and_next()
            self._play_accum = 0.0
            self._invalidate_frame_cache()
            return self._refresh_outputs(msg)

        return self._run_locked(_impl)

    def on_prev_episode(self):
        def _impl():
            msg = self.session.go_to_previous_episode()
            self._play_accum = 0.0
            self._invalidate_frame_cache()
            return self._refresh_outputs(msg)

        return self._run_locked(_impl)

    def on_next_episode(self):
        def _impl():
            msg = self.session.go_to_next_episode()
            self._play_accum = 0.0
            self._invalidate_frame_cache()
            return self._refresh_outputs(msg)

        return self._run_locked(_impl)

    def build(self):
        require_package("gradio", extra="annotate")
        import gradio as gr

        session = self.session
        vocab = session.cfg.subtask_vocab
        default_speed = session.playback_speed
        max_frame = max(int(session.episode_length) - 1, 0)

        with gr.Blocks(title="LeRobot PI05 Subtask Annotator", theme=gr.themes.Soft()) as demo:
            gr.Markdown(
                "# PI05 Subtask Annotator\n"
                "Browser-based annotation with **individual camera views**, timeline scrubbing, "
                "variable speed, and one-click subtask buttons.\n\n"
                "**How to annotate:** play or scrub to the frame where the subtask *changes*, "
                "then click the matching subtask button (or press `1`–`6`). "
                "When done, press **Save & Next** (`Enter`). "
                "Use **Previous / Next episode** to revisit other episodes.\n\n"
                "**Keyboard:** `1`–`9` subtask · `Space` play/pause · `←`/`→` ±1 frame · "
                "`Z` undo · `Enter` save · `Backspace` prev episode · `PageDown` next episode\n\n"
                f"**Resume:** drafts saved to `{session.annotations_path}`; rerun the same command to continue."
            )
            gr.Markdown(
                f"**Cameras ({len(session.camera_keys)}):** `{', '.join(session.camera_keys)}` · "
                f"dataset {session.dataset_fps:g} fps · default speed ~{TARGET_PLAYBACK_FPS:g} fps"
            )

            progress = gr.Textbox(label="Progress", interactive=False)
            status = gr.Textbox(label="Status", interactive=False)
            gallery = gr.Gallery(
                label="Individual cameras",
                columns=min(3, max(len(session.camera_keys), 1)),
                height="auto",
            )
            timeline = gr.HTML(label="Timeline")
            seek_value = gr.Textbox(value="0", visible=False, elem_id="seek-value", interactive=True)
            seek_btn = gr.Button("Seek", visible=False, elem_id="seek-btn")
            speed_value = gr.Textbox(value=str(default_speed), visible=False, elem_id="speed-value", interactive=True)
            speed_apply_btn = gr.Button("Apply speed", visible=False, elem_id="speed-apply-btn")

            with gr.Row():
                frame_slider = gr.Slider(
                    minimum=0,
                    maximum=max(max_frame, 0),
                    step=1,
                    value=0,
                    label="Frame",
                    elem_id="frame-slider",
                )
                speed_slider = gr.Slider(
                    minimum=0.25,
                    maximum=MAX_PLAYBACK_SPEED,
                    value=default_speed,
                    step=0.25,
                    label=f"Speed (1.0 = real-time {session.dataset_fps:g} fps)",
                    elem_id="speed-slider",
                )

            with gr.Row():
                play_btn = gr.Button("Play / Pause", variant="primary", elem_id="play-btn")
                step_back_btn = gr.Button("◀ 1 frame", elem_id="step-back-btn")
                step_fwd_btn = gr.Button("1 frame ▶", elem_id="step-fwd-btn")
                jump_back_btn = gr.Button("⏪ -5s")
                jump_fwd_btn = gr.Button("+5s ⏩")
                undo_btn = gr.Button("Undo", elem_id="undo-btn")
                reset_btn = gr.Button("Reset episode")

            current_subtask = gr.Textbox(label="Current subtask", interactive=False)

            out_components = [gallery, frame_slider, progress, current_subtask, timeline, status]

            with gr.Row():
                for idx, label in enumerate(vocab[:9]):
                    btn = gr.Button(
                        f"{idx + 1}. {label}",
                        variant="secondary",
                        elem_id=f"subtask-btn-{idx + 1}",
                    )
                    btn.click(fn=lambda i=idx: self.on_subtask(i), outputs=out_components)

            with gr.Row():
                prev_episode_btn = gr.Button("← Previous episode", elem_id="prev-episode-btn")
                save_btn = gr.Button("Save & Next episode", variant="primary", elem_id="save-btn")
                next_episode_btn = gr.Button("Next episode →", elem_id="next-episode-btn")
                skip_btn = gr.Button("Skip episode")

            timer = gr.Timer(value=1.0 / TICK_HZ, active=True)
            timer.tick(fn=self.tick, outputs=out_components)

            seek_btn.click(fn=self.on_seek_frame, inputs=[seek_value], outputs=out_components)
            speed_apply_btn.click(fn=self.on_speed, inputs=[speed_value], outputs=out_components)
            play_btn.click(fn=self.on_toggle_play, outputs=out_components)
            step_back_btn.click(fn=self.on_step_back, outputs=out_components)
            step_fwd_btn.click(fn=self.on_step_forward, outputs=out_components)
            jump_back_btn.click(fn=self.on_jump_back, outputs=out_components)
            jump_fwd_btn.click(fn=self.on_jump_forward, outputs=out_components)
            undo_btn.click(fn=self.on_undo, outputs=out_components)
            reset_btn.click(fn=self.on_reset, outputs=out_components)
            save_btn.click(fn=self.on_save, outputs=out_components)
            prev_episode_btn.click(fn=self.on_prev_episode, outputs=out_components)
            next_episode_btn.click(fn=self.on_next_episode, outputs=out_components)
            skip_btn.click(fn=self.on_skip, outputs=out_components)

            demo.load(fn=lambda: self._run_locked(self._refresh_outputs), outputs=out_components, js=_KEYBOARD_JS)

        return demo

    def launch(self, launch_cfg: WebLaunchConfig) -> None:
        with _local_gradio_env():
            demo = self.build()
            logger.info(
                "Launching web annotator at http://%s:%d (playback %.1f fps @ %.2fx)",
                launch_cfg.server_name,
                launch_cfg.server_port,
                self.session.effective_fps,
                self.session.playback_speed,
            )
            demo.launch(
                server_name=launch_cfg.server_name,
                server_port=launch_cfg.server_port,
                share=launch_cfg.share,
                show_error=True,
            )


def launch_web_annotator(cfg: AnnotatorConfig, launch_cfg: WebLaunchConfig) -> AnnotatorSession:
    session = AnnotatorSession.create(cfg)
    if session.ep_dataset is None:
        logger.info("No episode loaded for annotation.")
        return session
    app = SubtaskWebAnnotator(session)
    app.launch(launch_cfg)
    return session
