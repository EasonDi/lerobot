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

"""FastAPI + WebSocket web UI for PI05 subtask annotation."""

import asyncio
import atexit
import base64
import logging
import threading
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import Any

import cv2

from lerobot.utils.import_utils import require_package

from .annotator_session import (
    AnnotatorConfig,
    AnnotatorSession,
    MAX_PLAYBACK_SPEED,
    MIN_PLAYBACK_SPEED,
    clamp_playback_speed,
)
from .episode_loader import compose_camera_grid, load_frame_cameras

logger = logging.getLogger(__name__)

TICK_HZ = 30.0
TARGET_PLAYBACK_FPS = 30.0
JPEG_QUALITY = 82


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


def _static_dir() -> Path:
    return Path(resources.files("lerobot.data_processing.pi05_subtask_annotation")) / "static"


class SubtaskFastAPIAnnotator:
    def __init__(self, session: AnnotatorSession):
        self.session = session
        self.session.playback_speed = _default_web_playback_speed(session)
        self._session_lock = threading.RLock()
        self._play_accum = 0.0
        self._last_frame_sent: int | None = None
        self._connections: set[Any] = set()
        self._conn_lock = asyncio.Lock()
        self._stop_event = asyncio.Event()
        self._playback_task: asyncio.Task | None = None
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

    def _encode_frame_jpeg_b64(self) -> str | None:
        session = self.session
        if session.ep_dataset is None or session.episode_length <= 0:
            return None
        session.clamp_frame_index()
        assert session.ep_dataset is not None
        cameras = load_frame_cameras(session.ep_dataset, session.frame_index, session.camera_keys)
        grid_rgb = compose_camera_grid(cameras, max_width=1920, tile_height=480)
        grid_bgr = cv2.cvtColor(grid_rgb, cv2.COLOR_RGB2BGR)
        ok, buf = cv2.imencode(".jpg", grid_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY])
        if not ok:
            return None
        return base64.b64encode(buf.tobytes()).decode("ascii")

    def _build_update(self, *, include_frame: bool, status: str = "") -> dict[str, Any]:
        session = self.session
        payload: dict[str, Any] = {
            "type": "update",
            "state": session.client_state(),
        }
        if status:
            payload["state"]["status"] = status
        if include_frame:
            jpeg_b64 = self._encode_frame_jpeg_b64()
            if jpeg_b64 is not None:
                payload["frame_jpeg_b64"] = jpeg_b64
                self._last_frame_sent = session.frame_index
        return payload

    async def _broadcast(self, message: dict[str, Any]) -> None:
        async with self._conn_lock:
            dead: list[Any] = []
            for ws in self._connections:
                try:
                    await ws.send_json(message)
                except Exception:
                    dead.append(ws)
            for ws in dead:
                self._connections.discard(ws)

    async def _send_update(self, *, include_frame: bool, status: str = "") -> None:
        message = await asyncio.to_thread(
            self._run_locked, self._build_update, include_frame=include_frame, status=status
        )
        await self._broadcast(message)

    def _tick_impl(self) -> bool:
        session = self.session
        if not session.playing or session.ep_dataset is None:
            return False

        was_playing = session.playing
        self._play_accum += session.dataset_fps * session.playback_speed / TICK_HZ
        frame_changed = False
        while self._play_accum >= 1.0 and session.frame_index < session.episode_length - 1:
            session.set_frame(session.frame_index + 1)
            self._play_accum -= 1.0
            frame_changed = True
        if session.frame_index >= session.episode_length - 1:
            session.playing = False
        return frame_changed or (was_playing and not session.playing)

    async def _playback_loop(self) -> None:
        while not self._stop_event.is_set():
            await asyncio.sleep(1.0 / TICK_HZ)
            should_send_frame = await asyncio.to_thread(self._run_locked, self._tick_impl)
            if should_send_frame:
                await self._send_update(include_frame=True)

    async def _handle_action(self, action: str, data: dict[str, Any]) -> str:
        status = ""

        def _toggle_play():
            self.session.toggle_play()
            self._play_accum = 0.0

        def _seek(frame: int):
            self.session.set_frame(frame)
            self.session.pause()
            self._play_accum = 0.0

        def _speed(value: float):
            self.session.playback_speed = clamp_playback_speed(value)

        def _subtask(index: int):
            self.session.apply_subtask(index)
            return f"Set subtask [{index + 1}] at frame {self.session.frame_index}"

        def _undo():
            self.session.undo()
            return "Undid last transition"

        def _reset():
            self.session.reset_episode()
            return "Reset episode annotations"

        def _jump(direction: int):
            self.session.jump(direction)

        def _step(delta: int):
            self.session.set_frame(self.session.frame_index + delta)
            self.session.pause()

        def _save():
            if self.session.ep_dataset is None:
                return "Nothing to save"
            self.session.pause()
            msg, _has_next = self.session.save_and_next()
            self._play_accum = 0.0
            self._last_frame_sent = None
            return msg

        def _skip():
            if self.session.ep_dataset is None:
                return "Nothing to skip"
            self.session.pause()
            msg, _has_next = self.session.skip_and_next()
            self._play_accum = 0.0
            self._last_frame_sent = None
            return msg

        def _prev_episode():
            msg = self.session.go_to_previous_episode()
            self._play_accum = 0.0
            self._last_frame_sent = None
            return msg

        def _next_episode():
            msg = self.session.go_to_next_episode()
            self._play_accum = 0.0
            self._last_frame_sent = None
            return msg

        def _dispatch():
            nonlocal status
            if action == "toggle_play":
                _toggle_play()
            elif action == "play":
                self.session.playing = True
                self._play_accum = 0.0
            elif action == "pause":
                self.session.pause()
                self._play_accum = 0.0
            elif action == "seek":
                _seek(int(data.get("frame", self.session.frame_index)))
            elif action == "speed":
                _speed(float(data.get("value", self.session.playback_speed)))
            elif action == "subtask":
                status = _subtask(int(data.get("index", 0)))
            elif action == "undo":
                status = _undo()
            elif action == "reset":
                status = _reset()
            elif action == "jump":
                _jump(int(data.get("direction", 1)))
            elif action == "step":
                _step(int(data.get("delta", 1)))
            elif action == "save":
                status = _save()
            elif action == "skip":
                status = _skip()
            elif action == "prev_episode":
                status = _prev_episode()
            elif action == "next_episode":
                status = _next_episode()
            else:
                status = f"Unknown action: {action}"

        await asyncio.to_thread(self._run_locked, _dispatch)
        include_frame = action not in {"play", "pause", "toggle_play", "speed"}
        await self._send_update(include_frame=include_frame, status=status)
        return status

    def build_app(self):
        require_package("fastapi", extra="annotate")
        require_package("uvicorn", extra="annotate")
        from fastapi import FastAPI, WebSocket, WebSocketDisconnect
        from fastapi.responses import FileResponse
        from fastapi.staticfiles import StaticFiles

        app = FastAPI(title="LeRobot PI05 Subtask Annotator")
        static_dir = _static_dir()

        class NoCacheStaticFiles(StaticFiles):
            async def get_response(self, path: str, scope):
                response = await super().get_response(path, scope)
                response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
                response.headers["Pragma"] = "no-cache"
                response.headers["Expires"] = "0"
                return response

        app.mount("/static", NoCacheStaticFiles(directory=str(static_dir)), name="static")

        @app.on_event("startup")
        async def _startup() -> None:
            self._stop_event.clear()
            self._playback_task = asyncio.create_task(self._playback_loop())

        @app.on_event("shutdown")
        async def _shutdown() -> None:
            self._stop_event.set()
            if self._playback_task is not None:
                self._playback_task.cancel()
                try:
                    await self._playback_task
                except asyncio.CancelledError:
                    pass

        @app.get("/")
        async def index() -> FileResponse:
            return FileResponse(
                static_dir / "index.html",
                headers={
                    "Cache-Control": "no-cache, no-store, must-revalidate",
                    "Pragma": "no-cache",
                    "Expires": "0",
                },
            )

        @app.get("/api/config")
        async def api_config() -> dict[str, float]:
            return {
                "min_playback_speed": MIN_PLAYBACK_SPEED,
                "max_playback_speed": MAX_PLAYBACK_SPEED,
            }

        @app.get("/api/state")
        async def api_state() -> dict[str, Any]:
            return await asyncio.to_thread(
                self._run_locked,
                lambda: self._build_update(include_frame=True),
            )

        @app.websocket("/ws")
        async def websocket_endpoint(ws: WebSocket) -> None:
            await ws.accept()
            async with self._conn_lock:
                self._connections.add(ws)
            try:
                await self._send_update(include_frame=True)
                while True:
                    message = await ws.receive_json()
                    action = str(message.get("action", ""))
                    await self._handle_action(action, message)
            except WebSocketDisconnect:
                pass
            finally:
                async with self._conn_lock:
                    self._connections.discard(ws)

        return app

    def launch(self, launch_cfg: WebLaunchConfig) -> None:
        import uvicorn

        app = self.build_app()
        logger.info(
            "Launching FastAPI annotator at http://%s:%d (playback %.1f fps @ %.2fx, max speed %.1fx)",
            launch_cfg.server_name,
            launch_cfg.server_port,
            self.session.effective_fps,
            self.session.playback_speed,
            MAX_PLAYBACK_SPEED,
        )
        if launch_cfg.share:
            logger.warning("--share is not supported for the FastAPI UI; ignored.")
        uvicorn.run(app, host=launch_cfg.server_name, port=launch_cfg.server_port, log_level="info")


def launch_web_annotator(cfg: AnnotatorConfig, launch_cfg: WebLaunchConfig) -> AnnotatorSession:
    session = AnnotatorSession.create(cfg)
    if session.ep_dataset is None:
        logger.info("No episode loaded for annotation.")
        return session
    app = SubtaskFastAPIAnnotator(session)
    app.launch(launch_cfg)
    return session
