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

"""
Manually annotate PI05 subtask labels on an existing LeRobot dataset.

Requires:
  - pip install 'lerobot[dataset,annotate]'     # web UI (FastAPI, recommended)
  - pip install 'lerobot[dataset,annotate]' --ui gradio  # legacy Gradio UI
  - OpenCV window still available via --ui opencv

Note: The default web UI uses FastAPI + WebSocket + canvas (no Gradio flicker).
If you use Clash/VPN with a ``socks://`` system proxy, the legacy Gradio UI clears those
proxy env vars while Gradio starts (local-only traffic on 127.0.0.1).

Workflow:
  1. annotate (--ui web by default) — replay episodes, mark subtask switch points
  2. export (optional if --export_after_annotate) — write per-frame ``subtask`` column

Resume / exit early:
  - Draft annotations are written to ``<dataset>/annotations/subtask_segments.json`` whenever
    you mark a subtask, undo, reset, or switch episodes. Press **Save & Next** to mark an
    episode as finished.
  - Stop anytime (Ctrl+C), then rerun the same command with ``--resume true`` (default) to
    continue from the first unfinished episode. Use ``--resume false`` to review from episode 0.
  - Use **Previous episode** in the web UI (``Backspace``) or OpenCV (``B``) to revisit earlier
    episodes and edit saved labels.

Examples:

Web UI (all cameras, timeline slider, speed control):

```bash
lerobot-annotate-subtask \\
    --mode annotate \\
    --ui web \\
    --repo_id local/gyl_dataset \\
    --root /path/to/20260630_gyl_fixed_merged \\
    --subtask_list='["step one", "step two", "step three"]' \\
    --export_after_annotate true \\
    --output_root /path/to/20260630_gyl_fixed_merged_subtask
```

OpenCV fallback (headless servers: use web UI instead):

```bash
lerobot-annotate-subtask \\
    --mode annotate \\
    --ui opencv \\
    --repo_id local/gyl_dataset \\
    --root /path/to/dataset \\
    --subtask_list='["step one", "step two"]' \\
    --camera_keys='["observation.images.top"]'
```
"""

import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path
from pprint import pformat

from lerobot.configs import parser
from lerobot.data_processing.pi05_subtask_annotation.annotator_session import AnnotatorConfig
from lerobot.data_processing.pi05_subtask_annotation.export_to_dataset import export_annotated_dataset
from lerobot.data_processing.pi05_subtask_annotation.fastapi_annotator import WebLaunchConfig, launch_web_annotator
from lerobot.data_processing.pi05_subtask_annotation.playback_annotator import annotate_dataset_opencv
from lerobot.data_processing.pi05_subtask_annotation.segment_io import default_annotations_path
from lerobot.utils.utils import init_logging


@dataclass
class AnnotateSubtaskConfig:
    mode: str = "annotate"
    ui: str = "web"
    repo_id: str = ""
    root: str | Path | None = None
    subtask_list: list[str] = field(default_factory=list)
    camera_key: str | None = None
    camera_keys: list[str] | None = None
    episodes: list[int] | None = None
    resume: bool = True
    playback_fps: float | None = None
    playback_speed: float = 1.0
    jump_seconds: float = 5.0
    annotations_path: str | Path | None = None
    export_after_annotate: bool = False
    output_repo_id: str | None = None
    output_root: str | Path | None = None
    push_to_hub: bool = False
    server_name: str = "127.0.0.1"
    server_port: int = 7860
    share: bool = False

    def __post_init__(self) -> None:
        if not self.repo_id:
            raise ValueError("--repo_id is required")
        if not self.subtask_list:
            raise ValueError("--subtask_list must contain at least one subtask label")
        if self.mode not in ("annotate", "export"):
            raise ValueError(f"Unsupported mode {self.mode!r}. Expected 'annotate' or 'export'.")
        if self.ui not in ("web", "opencv", "gradio"):
            raise ValueError(f"Unsupported ui {self.ui!r}. Expected 'web', 'opencv', or 'gradio'.")

    def resolved_camera_keys(self) -> list[str] | None:
        if self.camera_keys is not None:
            return self.camera_keys
        if self.camera_key is not None:
            return [self.camera_key]
        return None

    def to_annotator_config(self, annotations_path: Path) -> AnnotatorConfig:
        return AnnotatorConfig(
            repo_id=self.repo_id,
            root=self.root,
            subtask_vocab=self.subtask_list,
            camera_keys=self.resolved_camera_keys(),
            episodes=self.episodes,
            resume=self.resume,
            playback_fps=self.playback_fps,
            playback_speed=self.playback_speed,
            jump_seconds=self.jump_seconds,
            annotations_path=annotations_path,
        )


def _resolve_annotations_path(cfg: AnnotateSubtaskConfig) -> Path:
    if cfg.annotations_path is not None:
        return Path(cfg.annotations_path)
    if cfg.root is None:
        raise ValueError("--root is required when --annotations_path is not set")
    return default_annotations_path(Path(cfg.root))


@parser.wrap()
def main(cfg: AnnotateSubtaskConfig) -> None:
    init_logging()
    logging.info(pformat(asdict(cfg)))

    annotations_path = _resolve_annotations_path(cfg)
    annotator_cfg = cfg.to_annotator_config(annotations_path)

    if cfg.mode == "annotate":
        if cfg.ui == "web":
            launch_web_annotator(
                annotator_cfg,
                WebLaunchConfig(
                    server_name=cfg.server_name,
                    server_port=cfg.server_port,
                    share=cfg.share,
                ),
            )
        elif cfg.ui == "gradio":
            from lerobot.data_processing.pi05_subtask_annotation.web_annotator import (
                WebLaunchConfig as GradioLaunchConfig,
                launch_web_annotator as launch_gradio_annotator,
            )

            launch_gradio_annotator(
                annotator_cfg,
                GradioLaunchConfig(
                    server_name=cfg.server_name,
                    server_port=cfg.server_port,
                    share=cfg.share,
                ),
            )
        else:
            annotate_dataset_opencv(annotator_cfg)

        if cfg.export_after_annotate:
            export_annotated_dataset(
                repo_id=cfg.repo_id,
                root=cfg.root,
                annotations_path=annotations_path,
                output_repo_id=cfg.output_repo_id,
                output_root=cfg.output_root,
                push_to_hub=cfg.push_to_hub,
            )
        return

    export_annotated_dataset(
        repo_id=cfg.repo_id,
        root=cfg.root,
        annotations_path=annotations_path,
        output_repo_id=cfg.output_repo_id,
        output_root=cfg.output_root,
        push_to_hub=cfg.push_to_hub,
    )


if __name__ == "__main__":
    main()
