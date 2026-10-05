"""Episode video for the ManiSkill harness: every control step as one frame (side camera | wrist camera) with a
status bar, plus a held card after each model call showing its time, tokens, cost and the agent's stated plan.

Harness-side only: frames come from the observations the env already renders each step, and the cards read the
planner's usage after the call returns. Nothing here is visible to the agent.
"""
from __future__ import annotations

import textwrap
import time
from typing import Optional

import numpy as np
from PIL import Image, ImageDraw, ImageFont

BAR_H = 56
CARD_S = 2.5  # seconds a model-call card stays on screen


def _font(size: int):
    for path in ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
                 "/opt/conda/envs/SB/lib/python3.10/site-packages/cv2/qt/fonts/DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


class EpisodeVideo:
    def __init__(self, path: str, title: str, fps: int = 20, panel_px: int = 512):
        import imageio
        self.path, self.title, self.fps, self.px = path, title, fps, panel_px
        self.w = imageio.get_writer(path, fps=fps, codec="libx264", quality=7, pixelformat="yuv420p",
                                    macro_block_size=8)
        self.f_bar, self.f_card = _font(18), _font(20)
        self.last: Optional[np.ndarray] = None
        self.calls, self.cost, self.tokens, self.model_s = 0, 0.0, 0, 0.0
        self.step, self.budget, self.t0 = 0, None, time.monotonic()
        self.n_frames = 0

    def _panels(self, raw_obs, side: str, wrist: Optional[str]) -> np.ndarray:
        def img(cam):
            x = raw_obs["sensor_data"][cam]["rgb"]
            x = (x.detach().cpu().numpy() if hasattr(x, "detach") else np.asarray(x))[0][..., :3].astype(np.uint8)
            return np.asarray(Image.fromarray(x).resize((self.px, self.px), Image.BILINEAR))
        ims = [img(side)] + ([img(wrist)] if wrist and wrist in raw_obs["sensor_data"] else [])
        return np.concatenate(ims, axis=1)

    def _bar(self, frame: np.ndarray, text2: str) -> np.ndarray:
        im = Image.new("RGB", (frame.shape[1], frame.shape[0] + BAR_H), (20, 20, 24))
        im.paste(Image.fromarray(frame), (0, BAR_H))
        d = ImageDraw.Draw(im)
        d.text((10, 6), self.title, fill=(240, 240, 240), font=self.f_bar)
        d.text((10, 30), text2, fill=(170, 210, 255), font=self.f_bar)
        return np.asarray(im)

    def _status(self) -> str:
        b = f"/{self.budget}" if self.budget else ""
        return (f"step {self.step}{b}  sim {self.step / self.fps:.1f}s  |  model calls {self.calls}  "
                f"model time {self.model_s:.0f}s  tokens {self.tokens / 1000:.1f}k  cost ${self.cost:.2f}")

    def frame(self, raw_obs, side: str, wrist: Optional[str], step: int, budget: Optional[int]):
        self.step, self.budget = step, budget
        self.last = self._panels(raw_obs, side, wrist)
        self.w.append_data(self._bar(self.last, self._status()))
        self.n_frames += 1

    def card(self, usage: dict, answer: Optional[dict], kind: str):
        """Hold the last frame dimmed with a summary of the model call that just returned."""
        self.calls += 1
        self.cost += float(usage.get("cost_usd") or 0)
        self.tokens += int(usage.get("tokens_in") or 0) + int(usage.get("tokens_out") or 0)
        self.model_s += float(usage.get("latency_s") or 0)
        if self.last is None:
            return
        im = Image.fromarray((self.last * 0.35).astype(np.uint8))
        d = ImageDraw.Draw(im)
        lines = [f"model call {self.calls} ({kind}): {usage.get('latency_s', 0):.1f} s, "
                 f"{int(usage.get('tokens_in') or 0) / 1000:.1f}k in / {int(usage.get('tokens_out') or 0) / 1000:.1f}k out, "
                 f"${float(usage.get('cost_usd') or 0):.2f}"]
        if usage.get("error"):
            lines.append(f"error: {usage['error'][:120]}")
        if answer:
            if answer.get("difficulty"):  # triage call of the open agent
                lines.append(f"triage: difficulty {answer['difficulty']}; knowledge: {', '.join(answer.get('knowledge') or []) or 'none'}")
                lines += textwrap.wrap(f"task: {answer.get('task', '')}", 95)[:3]
                for h in (answer.get("hard_points") or [])[:3]:
                    lines += textwrap.wrap(f"hard point: {h}", 95)[:2]
            if answer.get("request_knowledge"):
                lines.append("asks for knowledge: " + ", ".join(answer["request_knowledge"]))
            if answer.get("task_done"):
                lines.append("verdict: task done")
            for key in ("assessment", "strategy"):
                if answer.get(key):
                    lines += textwrap.wrap(f"{key}: {answer[key]}", 95)[:5]
            if answer.get("measure") and not answer.get("waypoints"):
                lines.append("asks to measure: " + ", ".join(m.get("id", "") for m in answer["measure"])[:110])
            if answer.get("waypoints"):
                lines.append(f"program: {len(answer['waypoints'])} waypoints: "
                             + ", ".join(w.get("name", "") for w in answer["waypoints"])[:300])
        y = 16
        for ln in lines:
            for sub in textwrap.wrap(ln, 100) or [""]:
                d.text((16, y), sub, fill=(255, 255, 255), font=self.f_card)
                y += 26
        fr = self._bar(np.asarray(im), self._status())
        for _ in range(int(CARD_S * self.fps)):
            self.w.append_data(fr)
            self.n_frames += 1

    def close(self):
        self.w.close()
