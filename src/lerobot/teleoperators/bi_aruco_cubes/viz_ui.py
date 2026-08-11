#!/usr/bin/env python

# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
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

"""OpenCV HUD for ``bi_aruco_cubes`` (camera + origin/cube status panel)."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from .aruco_cube_tracker import TrackerFrame, rotation_xyz_deg

# Panel theme (BGR)
_BG = (28, 28, 32)
_CARD = (42, 42, 48)
_CARD_LOST = (40, 40, 55)
_MUTED = (150, 150, 155)
_TEXT = (235, 235, 235)
_ACCENT = (220, 180, 60)
_OK = (80, 200, 120)
_WARN = (60, 160, 255)
_BAD = (70, 70, 220)
_BAR_BG = (55, 55, 62)


def hand_debug(tracked: TrackerFrame | None, side: str) -> dict[str, Any]:
    out: dict[str, Any] = {
        "faces": [],
        "n_faces": 0,
        "reproj_err_px": None,
        "frames_since_grounding": None,
        "rx": None,
        "ry": None,
        "rz": None,
        "jitter_trans_raw_mm": None,
        "jitter_trans_filt_mm": None,
        "jitter_rot_raw_deg": None,
        "jitter_rot_filt_deg": None,
        "n_ground_faces": None,
    }
    if tracked is None:
        return out
    pose = tracked.left if side == "left" else tracked.right
    t_table = tracked.left_in_table if side == "left" else tracked.right_in_table
    if pose is not None:
        out["faces"] = list(pose.marker_ids)
        out["n_faces"] = len(pose.marker_ids)
        out["reproj_err_px"] = pose.reproj_err_px
        out["frames_since_grounding"] = pose.frames_since_grounding
        out["jitter_trans_raw_mm"] = pose.jitter_trans_raw_mm
        out["jitter_trans_filt_mm"] = pose.jitter_trans_filt_mm
        out["jitter_rot_raw_deg"] = pose.jitter_rot_raw_deg
        out["jitter_rot_filt_deg"] = pose.jitter_rot_filt_deg
        out["n_ground_faces"] = pose.n_ground_faces
    if t_table is not None:
        rx, ry, rz = rotation_xyz_deg(t_table[:3, :3])
        out["rx"], out["ry"], out["rz"] = rx, ry, rz
    return out


def _text_size(text: str, scale: float, thick: int = 1) -> tuple[int, int, int]:
    (tw, th), bl = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    return int(tw), int(th), int(bl)


def _put(img: np.ndarray, text: str, org: tuple[int, int], scale: float, color, thick: int = 1) -> None:
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def _put_top(img: np.ndarray, text: str, x: int, top: int, scale: float, color, thick: int = 1) -> int:
    """Draw text with ``top`` as the top of glyphs; returns y below the line (+gap)."""
    _, th, bl = _text_size(text, scale, thick)
    _put(img, text, (x, top + th), scale, color, thick)
    return top + th + bl + 6


def _truncate(text: str, scale: float, max_w: int, thick: int = 1) -> str:
    if max_w <= 0:
        return ""
    if _text_size(text, scale, thick)[0] <= max_w:
        return text
    ell = ".."
    while text and _text_size(text + ell, scale, thick)[0] > max_w:
        text = text[:-1]
    return text + ell if text else ell


def _pill(img: np.ndarray, x: int, top: int, label: str, bg, fg=_TEXT) -> tuple[int, int]:
    """Draw pill at (x, top). Returns (width, height)."""
    scale, thick = 0.40, 1
    tw, th, bl = _text_size(label, scale, thick)
    pad_x, pad_y = 7, 4
    w, h = tw + 2 * pad_x, th + bl + 2 * pad_y
    cv2.rectangle(img, (x, top), (x + w, top + h), bg, -1, cv2.LINE_AA)
    _put(img, label, (x + pad_x, top + pad_y + th), scale, fg, thick)
    return w, h


def _kv_row(img: np.ndarray, x: int, top: int, key: str, val: str, width: int) -> int:
    """Left key, right value; no overlap. Returns next top."""
    ks, vs = 0.38, 0.40
    tw_k, th_k, bl_k = _text_size(key, ks, 1)
    gap = 10
    max_val_w = max(20, width - tw_k - gap)
    val = _truncate(val, vs, max_val_w, 1)
    tw_v, th_v, bl_v = _text_size(val, vs, 1)
    line_h = max(th_k + bl_k, th_v + bl_v)
    _put(img, key, (x, top + th_k), ks, _MUTED, 1)
    _put(img, val, (x + width - tw_v, top + th_v), vs, _TEXT, 1)
    return top + line_h + 7


def _hbar(img: np.ndarray, x: int, top: int, w: int, h: int, frac: float, color) -> None:
    frac = float(np.clip(frac, 0.0, 1.0))
    cv2.rectangle(img, (x, top), (x + w, top + h), _BAR_BG, -1, cv2.LINE_AA)
    fill = max(0, int(round(w * frac)))
    if fill > 0:
        cv2.rectangle(img, (x, top), (x + fill, top + h), color, -1, cv2.LINE_AA)


def _draw_hand_card(
    panel: np.ndarray,
    *,
    x0: int,
    y0: int,
    width: int,
    side: str,
    ok: bool,
    src: str,
    action: dict[str, float],
    dbg: dict,
) -> int:
    """Draw one hand card with sequential vertical layout; returns bottom y."""
    pad = 12
    inner_w = width - 2 * pad
    bg = _CARD if ok else _CARD_LOST

    strip_h = 800
    strip = np.full((strip_h, width, 3), bg, dtype=np.uint8)
    x = pad
    top = pad

    title_color = (180, 210, 255) if side == "left" else (180, 190, 255)
    top = _put_top(strip, side.upper(), x, top, 0.55, title_color, 2)

    clutch_on = action.get(f"{side}_clutch", 0.0) >= 0.5
    px = x
    if ok:
        dw, dh = _pill(strip, px, top, "TRACK", _OK, (20, 30, 20))
    else:
        dw, dh = _pill(strip, px, top, "LOST", _BAD, (240, 240, 240))
    px += dw + 6
    if clutch_on:
        _pill(strip, px, top, "CLUTCH", _OK, (20, 30, 20))
    else:
        _pill(strip, px, top, "CLUTCH", (70, 70, 80), _MUTED)
    top += dh + 10

    faces = dbg.get("faces", [])
    faces_s = ",".join(str(i) for i in faces) if faces else "-"
    err = dbg.get("reproj_err_px")
    err_s = f"{err:.2f}px" if err is not None else "-"
    gnd = dbg.get("frames_since_grounding")
    gnd_s = str(gnd) if gnd is not None and gnd < 10**8 else "-"
    ng = dbg.get("n_ground_faces")
    ng_s = str(ng) if ng is not None else "-"

    top = _kv_row(strip, x, top, "source", str(src), inner_w)
    top = _kv_row(strip, x, top, "faces", f"[{faces_s}]  gnd_n={ng_s}", inner_w)
    top = _kv_row(strip, x, top, "err / age", f"{err_s} / {gnd_s}", inner_w)

    rx, ry, rz = dbg.get("rx"), dbg.get("ry"), dbg.get("rz")
    if rx is not None and ry is not None and rz is not None:
        top = _kv_row(strip, x, top, "rxyz deg", f"{rx:+.0f}  {ry:+.0f}  {rz:+.0f}", inner_w)
    else:
        top = _kv_row(strip, x, top, "rxyz deg", "need origin+cube", inner_w)

    dx = action.get(f"{side}_delta_x", 0.0)
    dy = action.get(f"{side}_delta_y", 0.0)
    dz = action.get(f"{side}_delta_z", 0.0)
    drz = action.get(f"{side}_delta_rz", 0.0)
    top = _kv_row(strip, x, top, "dxyz m", f"{dx:+.3f}  {dy:+.3f}  {dz:+.3f}", inner_w)
    top = _kv_row(strip, x, top, "drz deg", f"{drz:+.1f}", inner_w)

    grip = float(np.clip(action.get(f"{side}_gripper", 1.0), 0.0, 1.0))
    gcolor = _OK if clutch_on else _WARN
    tw_g, th_g, bl_g = _text_size("grip", 0.38, 1)
    bar_h = 12
    row_h = max(th_g + bl_g, bar_h)
    _put(strip, "grip", (x, top + th_g), 0.38, _MUTED, 1)
    bar_x = x + tw_g + 10
    val = f"{grip:.2f}"
    tw_v, th_v, _ = _text_size(val, 0.36, 1)
    bar_w = max(40, inner_w - (bar_x - x) - tw_v - 8)
    _hbar(strip, bar_x, top + (row_h - bar_h) // 2, bar_w, bar_h, grip, gcolor)
    _put(strip, val, (bar_x + bar_w + 6, top + th_v), 0.36, _TEXT, 1)
    top += row_h + 10

    jtr, jtf = dbg.get("jitter_trans_raw_mm"), dbg.get("jitter_trans_filt_mm")
    jrr, jrf = dbg.get("jitter_rot_raw_deg"), dbg.get("jitter_rot_filt_deg")
    if jtr is not None and jtf is not None:
        top = _kv_row(strip, x, top, "jitter xyz", f"{jtr:.1f} -> {jtf:.1f} mm", inner_w)
        half = (inner_w - 6) // 2
        _hbar(strip, x, top, half, 8, min(1.0, float(jtr) / 15.0), _BAD)
        _hbar(strip, x + half + 6, top, half, 8, min(1.0, float(jtf) / 15.0), _OK)
        top += 16
    else:
        top = _kv_row(strip, x, top, "jitter xyz", "-", inner_w)

    if jrr is not None and jrf is not None:
        top = _kv_row(strip, x, top, "jitter rot", f"{jrr:.2f} -> {jrf:.2f} deg", inner_w)
    else:
        top = _kv_row(strip, x, top, "jitter rot", "-", inner_w)

    h_card = top + pad
    panel[y0 : y0 + h_card, x0 : x0 + width] = strip[:h_card]
    return y0 + h_card


def compose_ui(
    camera_bgr: np.ndarray,
    *,
    action: dict[str, float],
    tracked_ok: dict[str, bool],
    origin_source: str,
    hand_sources: dict[str, str],
    hand_debug: dict[str, dict],
    dt_ms: float,
    panel_w: int = 360,
    footer_lines: tuple[str, ...] | None = None,
) -> np.ndarray:
    """Camera (left) + dark status panel (right)."""
    h, w = camera_bgr.shape[:2]
    panel_w = max(320, int(panel_w))

    panel = np.full((2000, panel_w, 3), _BG, dtype=np.uint8)

    top = 14
    top = _put_top(panel, "bi_aruco_cubes", 14, top, 0.62, _ACCENT, 2)
    ms = f"{dt_ms:.0f} ms"
    tw, th, _ = _text_size(ms, 0.42, 1)
    _put(panel, ms, (panel_w - tw - 14, 14 + th), 0.42, _MUTED, 1)

    origin_top = top + 4
    origin_h = 40
    cv2.rectangle(panel, (10, origin_top), (panel_w - 10, origin_top + origin_h), _CARD, -1, cv2.LINE_AA)
    _put_top(panel, "ORIGIN", 20, origin_top + 10, 0.40, _MUTED, 1)
    pill_x = 100
    if origin_source == "live":
        _pill(panel, pill_x, origin_top + 8, "LIVE", _OK, (20, 30, 20))
    elif origin_source == "held":
        _pill(panel, pill_x, origin_top + 8, "HELD", _WARN, (20, 20, 30))
    else:
        pw, _ = _pill(panel, pill_x, origin_top + 8, "NONE", _BAD, (240, 240, 240))
        _put_top(panel, "show ID0", pill_x + pw + 10, origin_top + 12, 0.38, _WARN, 1)
    top = origin_top + origin_h + 12

    card_w = panel_w - 20
    top = _draw_hand_card(
        panel,
        x0=10,
        y0=top,
        width=card_w,
        side="left",
        ok=tracked_ok.get("left", False),
        src=hand_sources.get("left", "none"),
        action=action,
        dbg=hand_debug.get("left", {}),
    )
    top += 10
    top = _draw_hand_card(
        panel,
        x0=10,
        y0=top,
        width=card_w,
        side="right",
        ok=tracked_ok.get("right", False),
        src=hand_sources.get("right", "none"),
        action=action,
        dbg=hand_debug.get("right", {}),
    )
    top += 16
    if footer_lines is None:
        footer_lines = ("o clear origin", "clutch: flat ON / tip OFF")
    for line in footer_lines:
        top = _put_top(panel, line, 14, top, 0.36, _MUTED, 1)
    top += 8

    panel_h = top
    panel = panel[:panel_h]

    canvas_h = max(h, panel_h)
    canvas = np.full((canvas_h, w + panel_w, 3), _BG, dtype=np.uint8)
    y_off = max(0, (canvas_h - h) // 2)
    canvas[y_off : y_off + h, :w] = camera_bgr
    canvas[:panel_h, w:] = panel
    if panel_h < canvas_h:
        canvas[panel_h:, w:] = _BG
    return canvas


def render_teleop_ui(
    *,
    vis_bgr: np.ndarray,
    tracked: TrackerFrame | None,
    action: dict[str, float],
    dt_ms: float,
    panel_w: int = 360,
    footer_lines: tuple[str, ...] | None = None,
) -> np.ndarray:
    """Build the full HUD from ``get_viz_frame()`` outputs."""
    tracked_ok = {
        "left": tracked is not None and tracked.left_in_table is not None,
        "right": tracked is not None and tracked.right_in_table is not None,
        "origin": tracked is not None and tracked.origin is not None,
    }
    origin_source = tracked.origin_source if tracked is not None else "none"
    hand_sources = {
        "left": tracked.left_source if tracked is not None else "none",
        "right": tracked.right_source if tracked is not None else "none",
    }
    debug = {
        "left": hand_debug(tracked, "left"),
        "right": hand_debug(tracked, "right"),
    }
    return compose_ui(
        vis_bgr,
        action=action,
        tracked_ok=tracked_ok,
        origin_source=origin_source,
        hand_sources=hand_sources,
        hand_debug=debug,
        dt_ms=dt_ms,
        panel_w=panel_w,
        footer_lines=footer_lines,
    )
