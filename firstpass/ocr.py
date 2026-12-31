"""Read text out of screenshots locally with RapidOCR (ONNX, CPU). Optional: `pip install firstpass[ocr]`."""
from __future__ import annotations

import io
from urllib.parse import urlparse

import httpx

from .text import clean

# Only fetch from where GitHub stores attachments, so an issue cannot make the server call other hosts.
HOSTS = {"github.com", "user-images.githubusercontent.com", "private-user-images.githubusercontent.com",
         "raw.githubusercontent.com", "cloud.githubusercontent.com", "camo.githubusercontent.com",
         "github-production-user-asset-6210df.s3.amazonaws.com"}
MAX_BYTES = 6_000_000
_engine = None


def allowed(url: str) -> bool:
    u = urlparse(url)
    return u.scheme == "https" and u.hostname in HOSTS


def read_image(data: bytes, min_score: float = 0.6) -> str:
    global _engine
    import numpy as np
    from PIL import Image
    from rapidocr_onnxruntime import RapidOCR

    if _engine is None:
        _engine = RapidOCR()
    img = Image.open(io.BytesIO(data)).convert("RGB")
    img.thumbnail((2400, 2400))
    result, _ = _engine(np.asarray(img))
    return "\n".join(text for _, text, score in result or [] if float(score) >= min_score)


def read_issue_images(body: str, limit: int = 2, transport: httpx.BaseTransport | None = None) -> str:
    """Best effort: a screenshot that cannot be fetched or read is skipped, never fatal."""
    out = []
    with httpx.Client(timeout=15, transport=transport) as http:
        for url in [u for u in clean(body).images if allowed(u)][:limit]:
            try:
                for _ in range(4):
                    r = http.get(url)
                    if not r.is_redirect:
                        break
                    url = str(r.next_request.url)
                    if not allowed(url):
                        raise ValueError("redirected off GitHub")
                r.raise_for_status()
                if len(r.content) <= MAX_BYTES:
                    out.append(read_image(r.content))
            except Exception:  # noqa: BLE001, S112
                continue
    return "\n".join(t for t in out if t)
