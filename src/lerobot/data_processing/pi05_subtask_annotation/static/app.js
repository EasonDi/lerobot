(() => {
  "use strict";

  const wsProtocol = window.location.protocol === "https:" ? "wss:" : "ws:";
  const wsUrl = `${wsProtocol}//${window.location.host}/ws`;

  const videoCanvas = document.getElementById("video-canvas");
  const videoCtx = videoCanvas.getContext("2d");
  const timelineCanvas = document.getElementById("timeline-canvas");
  const timelineCtx = timelineCanvas.getContext("2d");

  const progressEl = document.getElementById("progress");
  const statusEl = document.getElementById("status");
  const taskTextEl = document.getElementById("task-text");
  const timelineFooterEl = document.getElementById("timeline-footer");
  const currentSubtaskEl = document.getElementById("current-subtask");
  const frameSlider = document.getElementById("frame-slider");
  const speedSlider = document.getElementById("speed-slider");
  const speedValueEl = document.getElementById("speed-value");
  const subtaskButtonsEl = document.getElementById("subtask-buttons");

  let ws = null;
  let reconnectTimer = null;
  let state = null;
  let pendingFrameImage = null;
  let frameDrawScheduled = false;
  let sliderDragging = false;
  let speedDragging = false;
  let imageAspect = 16 / 9;

  const appRoot = document.querySelector(".app");
  const SPEED_MIN = 0.25;
  const SPEED_MAX = Number(appRoot?.dataset.maxPlaybackSpeed || 16);

  speedSlider.min = String(SPEED_MIN);
  speedSlider.max = String(SPEED_MAX);

  function applyPlaybackSpeedLimits(stateData) {
    const serverMax = Number(stateData.max_playback_speed);
    const serverMin = Number(stateData.min_playback_speed);
    speedSlider.max = String(Number.isFinite(serverMax) ? Math.max(serverMax, SPEED_MAX) : SPEED_MAX);
    speedSlider.min = String(Number.isFinite(serverMin) ? serverMin : SPEED_MIN);
  }

  function applyPlaybackSpeedValue(speed) {
    const clamped = Math.min(Math.max(speed, Number(speedSlider.min)), Number(speedSlider.max));
    speedSlider.value = String(clamped);
    speedValueEl.textContent = `${clamped.toFixed(2)}x`;
  }

  const pendingImage = new Image();
  const VIDEO_BG = "#0a0e14";
  const TIMELINE_BG = "#101722";
  const TIMELINE_CURSOR = "#f8fafc";

  function send(action, extra = {}) {
    if (!ws || ws.readyState !== WebSocket.OPEN) return;
    ws.send(JSON.stringify({ action, ...extra }));
  }

  function resizeCanvasToDisplaySize(canvas, fixedHeight) {
    const width = Math.max(1, canvas.clientWidth);
    const height =
      fixedHeight !== undefined
        ? fixedHeight
        : Math.max(1, Math.round(width * (canvas.height / Math.max(canvas.width, 1))));
    if (canvas.width !== width || canvas.height !== height) {
      canvas.width = width;
      canvas.height = height;
    }
  }

  function syncVideoCanvasSize() {
    const width = Math.max(1, videoCanvas.clientWidth);
    const height = Math.max(1, Math.round(width / imageAspect));
    videoCanvas.style.height = `${height}px`;
    if (videoCanvas.width !== width || videoCanvas.height !== height) {
      videoCanvas.width = width;
      videoCanvas.height = height;
    }
  }

  function drawVideoFrame() {
    if (!pendingFrameImage) return;
    syncVideoCanvasSize();
    const cw = videoCanvas.width;
    const ch = videoCanvas.height;
    const img = pendingFrameImage;

    videoCtx.fillStyle = VIDEO_BG;
    videoCtx.fillRect(0, 0, cw, ch);
    videoCtx.drawImage(img, 0, 0, cw, ch);
  }

  function drawTimeline(stateData) {
    resizeCanvasToDisplaySize(timelineCanvas, 44);
    const w = timelineCanvas.width;
    const h = timelineCanvas.height;
    const segments = stateData.timeline_segments || [];
    const maxFrame = Math.max(stateData.max_frame || 0, 1);
    const frameIndex = stateData.frame_index || 0;
    const episodeLength = Math.max(stateData.episode_length || 1, 1);

    timelineCtx.clearRect(0, 0, w, h);
    timelineCtx.fillStyle = TIMELINE_BG;
    timelineCtx.fillRect(0, 0, w, h);

    for (const segment of segments) {
      const x0 = (segment.start / episodeLength) * w;
      const x1 = (segment.end / episodeLength) * w;
      timelineCtx.fillStyle = segment.color || "#666";
      timelineCtx.fillRect(x0, 0, Math.max(x1 - x0, 1), h);
    }

    timelineCtx.strokeStyle = TIMELINE_CURSOR;
    timelineCtx.lineWidth = 2;
    const cursorX = (frameIndex / maxFrame) * w;
    timelineCtx.beginPath();
    timelineCtx.moveTo(cursorX, 0);
    timelineCtx.lineTo(cursorX, h);
    timelineCtx.stroke();

    const playing = stateData.playing ? "PLAY" : "PAUSE";
    const timeSec = (frameIndex / (stateData.dataset_fps || 30)).toFixed(2);
    timelineFooterEl.textContent =
      `frame ${frameIndex}/${stateData.max_frame || 0} | t=${timeSec}s | ` +
      `speed ${Number(stateData.playback_speed || 1).toFixed(2)}x | ${playing}`;
  }

  function scheduleFrameDraw() {
    if (frameDrawScheduled || !pendingFrameImage) return;
    frameDrawScheduled = true;
    requestAnimationFrame(() => {
      frameDrawScheduled = false;
      drawVideoFrame();
    });
  }

  function applyState(stateData, jpegB64) {
    state = stateData;
    progressEl.textContent = stateData.progress || "";
    statusEl.textContent = stateData.status || "";
    taskTextEl.textContent = stateData.task_text || "";
    currentSubtaskEl.textContent = stateData.current_subtask || "—";

    if (!sliderDragging) {
      frameSlider.max = String(stateData.max_frame || 0);
      frameSlider.value = String(stateData.frame_index || 0);
    }
    if (stateData.max_playback_speed != null || stateData.min_playback_speed != null) {
      applyPlaybackSpeedLimits(stateData);
    }
    if (!speedDragging) {
      applyPlaybackSpeedValue(Number(stateData.playback_speed || 1));
    }

    drawTimeline(stateData);

    if (jpegB64) {
      pendingImage.onload = () => {
        if (pendingImage.naturalWidth > 0 && pendingImage.naturalHeight > 0) {
          imageAspect = pendingImage.naturalWidth / pendingImage.naturalHeight;
        }
        pendingFrameImage = pendingImage;
        scheduleFrameDraw();
      };
      pendingImage.src = `data:image/jpeg;base64,${jpegB64}`;
    }
  }

  function renderSubtaskButtons(vocab) {
    subtaskButtonsEl.innerHTML = "";
    (vocab || []).slice(0, 9).forEach((label, index) => {
      const btn = document.createElement("button");
      btn.id = `subtask-btn-${index + 1}`;
      btn.className = "btn";
      btn.textContent = `${index + 1}. ${label}`;
      btn.addEventListener("click", () => send("subtask", { index }));
      subtaskButtonsEl.appendChild(btn);
    });
  }

  function connect() {
    if (ws) {
      ws.close();
      ws = null;
    }
    ws = new WebSocket(wsUrl);
    ws.onopen = () => {
      if (reconnectTimer) {
        clearTimeout(reconnectTimer);
        reconnectTimer = null;
      }
    };
    ws.onmessage = (event) => {
      const message = JSON.parse(event.data);
      if (message.type !== "update" || !message.state) return;
      if (subtaskButtonsEl.childElementCount === 0 && message.state.subtask_vocab) {
        renderSubtaskButtons(message.state.subtask_vocab);
      }
      applyState(message.state, message.frame_jpeg_b64);
    };
    ws.onclose = () => {
      reconnectTimer = setTimeout(connect, 1000);
    };
  }

  function timelineFrameFromEvent(event) {
    if (!state) return 0;
    const rect = timelineCanvas.getBoundingClientRect();
    const ratio = Math.min(Math.max((event.clientX - rect.left) / rect.width, 0), 1);
    return Math.round(ratio * (state.max_frame || 0));
  }

  timelineCanvas.addEventListener("click", (event) => {
    send("seek", { frame: timelineFrameFromEvent(event) });
  });

  frameSlider.addEventListener("pointerdown", () => {
    sliderDragging = true;
  });
  frameSlider.addEventListener("pointerup", () => {
    sliderDragging = false;
    send("seek", { frame: Number(frameSlider.value) });
  });
  frameSlider.addEventListener("change", () => {
    sliderDragging = false;
    send("seek", { frame: Number(frameSlider.value) });
  });

  speedSlider.addEventListener("pointerdown", () => {
    speedDragging = true;
  });
  speedSlider.addEventListener("input", () => {
    applyPlaybackSpeedValue(Number(speedSlider.value));
    send("speed", { value: Number(speedSlider.value) });
  });
  speedSlider.addEventListener("pointerup", () => {
    speedDragging = false;
  });
  speedSlider.addEventListener("change", () => {
    speedDragging = false;
    send("speed", { value: Number(speedSlider.value) });
  });

  document.getElementById("play-btn").addEventListener("click", () => send("toggle_play"));
  document.getElementById("step-back-btn").addEventListener("click", () => send("step", { delta: -1 }));
  document.getElementById("step-fwd-btn").addEventListener("click", () => send("step", { delta: 1 }));
  document.getElementById("jump-back-btn").addEventListener("click", () => send("jump", { direction: -1 }));
  document.getElementById("jump-fwd-btn").addEventListener("click", () => send("jump", { direction: 1 }));
  document.getElementById("undo-btn").addEventListener("click", () => send("undo"));
  document.getElementById("reset-btn").addEventListener("click", () => send("reset"));
  document.getElementById("save-btn").addEventListener("click", () => send("save"));
  document.getElementById("skip-btn").addEventListener("click", () => send("skip"));
  document.getElementById("prev-episode-btn").addEventListener("click", () => send("prev_episode"));
  document.getElementById("next-episode-btn").addEventListener("click", () => send("next_episode"));

  function isTypingTarget(el) {
    if (!el) return false;
    if (el.isContentEditable) return true;
    const tag = el.tagName;
    if (tag === "TEXTAREA" || tag === "SELECT") return true;
    if (tag === "INPUT") {
      const type = (el.type || "text").toLowerCase();
      return ["text", "number", "search", "password", "email", "url"].includes(type);
    }
    return false;
  }

  window.addEventListener("keydown", (event) => {
    if (isTypingTarget(event.target)) return;
    if (event.key >= "1" && event.key <= "9") {
      send("subtask", { index: Number(event.key) - 1 });
      event.preventDefault();
    } else if (event.key === " ") {
      send("toggle_play");
      event.preventDefault();
    } else if (event.key === "ArrowLeft") {
      send("step", { delta: -1 });
      event.preventDefault();
    } else if (event.key === "ArrowRight") {
      send("step", { delta: 1 });
      event.preventDefault();
    } else if (event.key === "z" || event.key === "Z") {
      send("undo");
      event.preventDefault();
    } else if (event.key === "Backspace") {
      send("prev_episode");
      event.preventDefault();
    } else if (event.key === "PageDown") {
      send("next_episode");
      event.preventDefault();
    } else if (event.key === "Enter") {
      send("save");
      event.preventDefault();
    }
  });

  window.addEventListener("resize", () => {
    if (state) drawTimeline(state);
    if (pendingFrameImage) scheduleFrameDraw();
  });

  connect();
})();
