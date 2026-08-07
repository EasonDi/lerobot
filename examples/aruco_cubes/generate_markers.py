#!/usr/bin/env python
"""Generate printable ArUco markers for bi-aruco-cubes teleop.

Layout (DICT_4X4_50):
  - ID 0:      desktop origin (default 60 mm)
  - IDs 1-6:   left cube faces (default 60 mm)
  - IDs 7-12:  right cube faces (default 60 mm)

Print the A4 PNGs at 100% scale (no "fit to page"), matte paper.
Measure the black square after printing and keep marker_length matching.

Example:
  python examples/aruco_cubes/generate_markers.py
  python examples/aruco_cubes/generate_markers.py --out_dir=/tmp/aruco_markers
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# Face order used by bi_aruco_cubes (cube local frame).
CUBE_FACE_ORDER: tuple[str, ...] = ("+Z", "-Z", "+X", "-X", "+Y", "-Y")
LEFT_IDS: tuple[int, ...] = (1, 2, 3, 4, 5, 6)
RIGHT_IDS: tuple[int, ...] = (7, 8, 9, 10, 11, 12)
ORIGIN_ID = 0
ARUCO_DICT_NAME = "DICT_4X4_50"


def _mm_to_px(mm: float, dpi: float) -> int:
    return max(1, int(round(mm / 25.4 * dpi)))


def _get_font(size: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    for name in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        "/usr/share/fonts/truetype/freefont/FreeSans.ttf",
    ):
        path = Path(name)
        if path.is_file():
            return ImageFont.truetype(str(path), size=size)
    return ImageFont.load_default()


def generate_marker_bgr(marker_id: int, side_px: int, border_bits: int = 1) -> np.ndarray:
    dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, ARUCO_DICT_NAME))
    if hasattr(cv2.aruco, "generateImageMarker"):
        img = cv2.aruco.generateImageMarker(dictionary, marker_id, side_px, borderBits=border_bits)
    else:
        img = np.zeros((side_px, side_px), dtype=np.uint8)
        cv2.aruco.drawMarker(dictionary, marker_id, side_px, img, border_bits)
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)


def make_labeled_card(
    marker_id: int,
    marker_mm: float,
    *,
    label: str,
    dpi: float,
    margin_mm: float = 8.0,
    label_mm: float = 10.0,
) -> Image.Image:
    """White card: marker at true print size + text label below."""
    marker_px = _mm_to_px(marker_mm, dpi)
    margin_px = _mm_to_px(margin_mm, dpi)
    label_h = _mm_to_px(label_mm, dpi)
    card_w = marker_px + 2 * margin_px
    card_h = marker_px + 2 * margin_px + label_h

    marker_bgr = generate_marker_bgr(marker_id, marker_px)
    marker_rgb = cv2.cvtColor(marker_bgr, cv2.COLOR_BGR2RGB)
    card = Image.new("RGB", (card_w, card_h), (255, 255, 255))
    card.paste(Image.fromarray(marker_rgb), (margin_px, margin_px))

    draw = ImageDraw.Draw(card)
    font = _get_font(max(14, label_h // 2))
    text = f"{label}  |  ID {marker_id}  |  {marker_mm:.0f} mm  |  {ARUCO_DICT_NAME}  |  label-UP=+Y"
    bbox = draw.textbbox((0, 0), text, font=font)
    tw = bbox[2] - bbox[0]
    x = max(margin_px, (card_w - tw) // 2)
    y = marker_px + margin_px + max(2, (label_h - (bbox[3] - bbox[1])) // 2)
    draw.text((x, y), text, fill=(0, 0, 0), font=font)
    return card


def _paste_grid(page: Image.Image, cards: list[Image.Image], *, cols: int, gap_px: int, origin: tuple[int, int]) -> None:
    x0, y0 = origin
    for i, card in enumerate(cards):
        r, c = divmod(i, cols)
        x = x0 + c * (card.width + gap_px)
        y = y0 + r * (card.height + gap_px)
        if x + card.width > page.width or y + card.height > page.height:
            raise ValueError(
                f"Card does not fit on A4 at current dpi/size (card {i}, pos=({x},{y}), "
                f"page={page.size}). Reduce marker size or dpi."
            )
        page.paste(card, (x, y))


def make_a4_page(dpi: float) -> Image.Image:
    w = _mm_to_px(210.0, dpi)
    h = _mm_to_px(297.0, dpi)
    return Image.new("RGB", (w, h), (255, 255, 255))


def draw_page_header(page: Image.Image, title: str, dpi: float) -> int:
    draw = ImageDraw.Draw(page)
    font = _get_font(_mm_to_px(5.0, dpi))
    margin = _mm_to_px(10.0, dpi)
    draw.text((margin, margin), title, fill=(0, 0, 0), font=font)
    note = "Print at 100% scale (Actual size). Do NOT fit-to-page. Matte paper recommended."
    draw.text((margin, margin + _mm_to_px(6.0, dpi)), note, fill=(40, 40, 40), font=font)
    return margin + _mm_to_px(14.0, dpi)


def build_outputs(
    out_dir: Path,
    *,
    origin_mm: float,
    cube_mm: float,
    dpi: float,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    singles = out_dir / "singles"
    sheets = out_dir / "a4_sheets"
    singles.mkdir(exist_ok=True)
    sheets.mkdir(exist_ok=True)

    face_map = {
        "dictionary": ARUCO_DICT_NAME,
        "origin": {"id": ORIGIN_ID, "size_mm": origin_mm, "role": "table_origin"},
        "left_cube": {
            "ids": list(LEFT_IDS),
            "size_mm": cube_mm,
            "faces": {face: mid for face, mid in zip(CUBE_FACE_ORDER, LEFT_IDS, strict=True)},
        },
        "right_cube": {
            "ids": list(RIGHT_IDS),
            "size_mm": cube_mm,
            "faces": {face: mid for face, mid in zip(CUBE_FACE_ORDER, RIGHT_IDS, strict=True)},
        },
        "print": {"dpi": dpi, "scale": "100% / Actual size"},
    }

    # --- individual cards ---
    origin_card = make_labeled_card(ORIGIN_ID, origin_mm, label="ORIGIN", dpi=dpi)
    origin_card.save(singles / f"id{ORIGIN_ID:02d}_ORIGIN_{origin_mm:.0f}mm.png")

    left_cards: list[Image.Image] = []
    for face, mid in zip(CUBE_FACE_ORDER, LEFT_IDS, strict=True):
        card = make_labeled_card(mid, cube_mm, label=f"LEFT {face}", dpi=dpi)
        card.save(singles / f"id{mid:02d}_LEFT_{face}_{cube_mm:.0f}mm.png")
        left_cards.append(card)

    right_cards: list[Image.Image] = []
    for face, mid in zip(CUBE_FACE_ORDER, RIGHT_IDS, strict=True):
        card = make_labeled_card(mid, cube_mm, label=f"RIGHT {face}", dpi=dpi)
        card.save(singles / f"id{mid:02d}_RIGHT_{face}_{cube_mm:.0f}mm.png")
        right_cards.append(card)

    gap = _mm_to_px(6.0, dpi)
    margin = _mm_to_px(10.0, dpi)

    # Sheet 1: origin (large, centered-ish)
    page0 = make_a4_page(dpi)
    y = draw_page_header(page0, "ArUco bi-cubes — Sheet 1/3: TABLE ORIGIN", dpi)
    page0.paste(origin_card, ((page0.width - origin_card.width) // 2, y + margin))
    page0.save(sheets / "sheet1_origin.png")

    # Sheet 2: left cube 2x3
    page1 = make_a4_page(dpi)
    y = draw_page_header(page1, "ArUco bi-cubes — Sheet 2/3: LEFT CUBE (IDs 1-6)", dpi)
    _paste_grid(page1, left_cards, cols=2, gap_px=gap, origin=(margin, y))
    page1.save(sheets / "sheet2_left_cube.png")

    # Sheet 3: right cube 2x3
    page2 = make_a4_page(dpi)
    y = draw_page_header(page2, "ArUco bi-cubes — Sheet 3/3: RIGHT CUBE (IDs 7-12)", dpi)
    _paste_grid(page2, right_cards, cols=2, gap_px=gap, origin=(margin, y))
    page2.save(sheets / "sheet3_right_cube.png")

    # Multi-page PDF (print-friendly)
    pdf_path = out_dir / "aruco_bi_cubes_print.pdf"
    page0.save(
        pdf_path,
        save_all=True,
        append_images=[page1, page2],
        resolution=dpi,
    )

    map_path = out_dir / "marker_id_map.json"
    map_path.write_text(json.dumps(face_map, indent=2) + "\n", encoding="utf-8")
    return face_map


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--out_dir",
        type=Path,
        default=Path(__file__).resolve().parent / "markers",
        help="Output directory (default: examples/aruco_cubes/markers)",
    )
    parser.add_argument("--origin_mm", type=float, default=60.0, help="Origin marker black-square size in mm")
    parser.add_argument("--cube_mm", type=float, default=60.0, help="Cube-face marker black-square size in mm")
    parser.add_argument("--dpi", type=float, default=300.0, help="Print raster DPI")
    args = parser.parse_args()

    face_map = build_outputs(
        args.out_dir,
        origin_mm=args.origin_mm,
        cube_mm=args.cube_mm,
        dpi=args.dpi,
    )
    print(f"Wrote markers to: {args.out_dir}")
    print(f"  PDF:  {args.out_dir / 'aruco_bi_cubes_print.pdf'}")
    print(f"  A4:   {args.out_dir / 'a4_sheets'}")
    print(f"  Map:  {args.out_dir / 'marker_id_map.json'}")
    print(json.dumps(face_map, indent=2))


if __name__ == "__main__":
    main()
