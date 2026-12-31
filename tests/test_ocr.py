import io

import httpx
import pytest

pytest.importorskip("rapidocr_onnxruntime")
from PIL import Image, ImageDraw, ImageFont

from firstpass import ocr


def shot(text: str) -> bytes:
    img = Image.new("RGB", (900, 120), "#1e1e1e")
    ImageDraw.Draw(img).text((20, 40), text, fill="#f48771", font=ImageFont.load_default(28))
    out = io.BytesIO()
    img.save(out, "PNG")
    return out.getvalue()


def test_reads_an_error_from_a_dark_screenshot():
    text = ocr.read_image(shot("Error: spawn git ENOENT"))
    assert "ENOENT" in text and "spawn" in text


def test_skips_what_it_cannot_fetch_and_never_leaves_github():
    asked = []

    def handler(r):
        asked.append(r.url.host)
        if r.url.path.endswith("away.png"):
            return httpx.Response(302, headers={"location": "http://169.254.169.254/latest"})
        return httpx.Response(200, content=shot("Permission denied"))

    host = "https://user-images.githubusercontent.com"
    body = f"![a](https://evil.example/x.png) ![b]({host}/away.png) ![c]({host}/ok.png)"
    text = ocr.read_issue_images(body, transport=httpx.MockTransport(handler))
    assert "Permission denied" in text.replace("Permissiondenied", "Permission denied")
    assert set(asked) == {"user-images.githubusercontent.com"}
