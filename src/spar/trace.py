"""Episode recording: one directory per episode with episode.json, per-attempt events, observations, overlays.

`EpisodeRecorder` writes to disk; `NullRecorder` drops everything (for embedding the agent in another system).
"""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from spar.types import to_jsonable

REPO_ROOT = Path(__file__).resolve().parents[2]


def code_version() -> Dict[str, Any]:
    def git(*args):
        try:
            return subprocess.run(["git", "-C", str(REPO_ROOT), *args], capture_output=True, text=True,
                                  timeout=10).stdout.strip()
        except Exception:
            return ""
    return {"git_commit": git("rev-parse", "HEAD") or "uncommitted", "git_dirty": bool(git("status", "--porcelain"))}


class EpisodeRecorder:
    def __init__(self, out_dir: str):
        self.dir = Path(out_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.record: Dict[str, Any] = {}

    def save_observation(self, obs, tag: str, camera: str = "side") -> str:
        cam = obs.cameras[camera]
        path = self.dir / f"obs_{tag}_{camera}_{obs.observation_id}.npz"
        np.savez_compressed(path, rgb=cam.rgb, depth_m=cam.depth_m, K=cam.rgb_intrinsics.K(),
                            T_base_camera=cam.T_base_camera, timestamp=cam.timestamp)
        return path.name

    def save_overlay(self, rgb: np.ndarray, masks: Dict[str, Optional[np.ndarray]], points_px: Dict[str, List[float]],
                     tag: str) -> str:
        from PIL import Image, ImageDraw
        img = rgb.astype(np.float32).copy()
        colors = [(255, 60, 60), (60, 160, 255), (60, 220, 60), (240, 200, 0)]
        for i, (name, m) in enumerate(masks.items()):
            if m is not None:
                img[m] = 0.5 * img[m] + 0.5 * np.array(colors[i % 4])
        im = Image.fromarray(img.clip(0, 255).astype(np.uint8)).resize((rgb.shape[1] * 2, rgb.shape[0] * 2),
                                                                         Image.NEAREST)
        d = ImageDraw.Draw(im)
        for i, (name, (u, v)) in enumerate(points_px.items()):
            u, v = 2 * u, 2 * v
            d.ellipse([u - 5, v - 5, u + 5, v + 5], outline=colors[i % 4], width=2)
            d.text((u + 7, v - 7), name, fill=colors[i % 4])
        path = self.dir / f"overlay_{tag}.png"
        im.save(path)
        return path.name

    def write_events(self, events, tag: str = "") -> str:
        path = self.dir / (f"events_{tag}.jsonl" if tag else "events.jsonl")
        with open(path, "w") as f:
            for e in events:
                f.write(json.dumps(to_jsonable(e)) + "\n")
        return path.name

    def finish(self, record: Dict[str, Any]) -> str:
        path = self.dir / "episode.json"
        with open(path, "w") as f:
            json.dump(to_jsonable(record), f, indent=2)
        return str(path)


class NullRecorder:
    """Recorder that keeps nothing on disk."""

    def save_observation(self, obs, tag: str, camera: str = "side") -> Optional[str]:
        return None

    def save_overlay(self, rgb, masks, points_px, tag: str) -> Optional[str]:
        return None

    def write_events(self, events, tag: str = "") -> Optional[str]:
        return None

    def finish(self, record: Dict[str, Any]) -> Optional[str]:
        return None


EpisodeLogger = EpisodeRecorder  # backwards-compatible name
