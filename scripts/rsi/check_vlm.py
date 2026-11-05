#!/usr/bin/env python3
"""Can this machine use a model server, and how fast? Standard library only (runs on the robot host or a Jetson as
is). Lists the served models, then times: a one-word reply, a reply about a camera-sized image (the upload of a
planning call), and a longer reply (tokens per second, which sets the planning time).

  python3 check_vlm.py --url http://127.0.0.1:8301/v1             # through an SSH tunnel
  python3 check_vlm.py --url http://10.100.25.251:8312/v1         # directly
For reference, on the coevo GPU server a Qwen3.5-9B planning call writes about 960 tokens and takes about 19 s.
"""
import argparse
import json
import os
import struct
import sys
import time
import urllib.error
import urllib.request
import zlib
import base64


def png(w=1280, h=720):
    """A noisy camera-sized PNG (compresses about as badly as a real camera image)."""
    rnd = os.urandom(w * h)
    rows = b"".join(b"\x00" + bytes(v for px in rnd[y * w:(y + 1) * w] for v in (px, px // 2, 255 - px))
                    for y in range(h))

    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xffffffff)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(rows, 6)) + chunk(b"IEND", b""))


def call(url, key, body, timeout):
    req = urllib.request.Request(url, data=json.dumps(body).encode() if body is not None else None,
                                 headers={"Content-Type": "application/json",
                                          **({"Authorization": f"Bearer {key}"} if key else {})})
    t = time.monotonic()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        out = json.loads(r.read())
    return out, time.monotonic() - t


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default=os.environ.get("SPAR_VLM_URL", "http://127.0.0.1:8301/v1"))
    ap.add_argument("--model", default=None, help="served model name (default: the first one listed)")
    ap.add_argument("--key-env", default="SPAR_VLM_KEY", help="environment variable holding the API key, if any")
    ap.add_argument("--timeout", type=float, default=300)
    a = ap.parse_args()
    url, key = a.url.rstrip("/"), os.environ.get(a.key_env, "")
    print(f"server: {url}")
    try:
        models, dt = call(url + "/models", key, None, 10)
    except (urllib.error.URLError, OSError) as e:
        print(f"  FAILED to reach it: {e}\n  -> no route or port closed: try the SSH tunnel, or check the address")
        return 1
    names = [m["id"] for m in models.get("data", [])]
    print(f"  reachable in {dt * 1000:.0f} ms; models: {', '.join(names) or '(none)'}")
    model = a.model or (names[0] if names else None)
    if not model:
        return 1
    base = {"model": model, "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}}

    def chat(content, max_tokens):
        out, dt = call(url + "/chat/completions", key, dict(base, max_tokens=max_tokens,
                                                            messages=[{"role": "user", "content": content}]), a.timeout)
        return out["choices"][0]["message"].get("content") or "", (out.get("usage") or {}).get("completion_tokens", 0), dt

    text, n, dt = chat("Reply with the single word OK.", 8)
    print(f"  one-word reply: {dt:.2f} s ({text.strip()[:20]!r})")
    img = base64.standard_b64encode(png()).decode()
    text, n, dt = chat([{"type": "image_url", "image_url": {"url": "data:image/png;base64," + img}},
                        {"type": "text", "text": "In five words, what is in this image?"}], 16)
    print(f"  with a {len(img) / 1e6:.1f} MB image: {dt:.2f} s")
    text, n, dt = chat("Count from 1 to 400, separated by commas.", 512)
    tps = n / dt if dt else 0
    print(f"  {n} tokens in {dt:.1f} s = {tps:.0f} tokens/s -> a 960-token plan takes about {960 / max(tps, 1e-6):.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
