"""Small helpers shared by the Streamlit pages (no Streamlit import here, so they're testable)."""
from __future__ import annotations

import io
from datetime import datetime
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np
import qrcode
from PIL import Image, ImageDraw

from .face import Box


def fmt_time(iso: str | None) -> str:
    if not iso:
        return ""
    try:
        return datetime.fromisoformat(iso).astimezone().strftime("%Y-%m-%d %H:%M")
    except ValueError:
        return iso


def join_url(base_url: str, join_code: str) -> str:
    return f"{base_url}/?join={join_code}"


def qr_png(text: str, box_size: int = 10) -> bytes:
    qr = qrcode.QRCode(error_correction=qrcode.constants.ERROR_CORRECT_M, box_size=box_size, border=3)
    qr.add_data(text)
    qr.make(fit=True)
    buf = io.BytesIO()
    qr.make_image(fill_color="black", back_color="white").save(buf, format="PNG")
    return buf.getvalue()


def decode_join_code(image_bytes: bytes) -> str | None:
    """Read a subject join code from a photo of the enrolment QR (URL or bare code)."""
    arr = np.frombuffer(image_bytes, np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        return None
    data, _, _ = cv2.QRCodeDetector().detectAndDecode(bgr)
    if not data:
        return None
    q = parse_qs(urlparse(data).query)
    if "join" in q:
        return q["join"][0].strip().upper()
    return data.strip().upper() if data.strip().isalnum() and len(data.strip()) <= 12 else None


def annotate(rgb: np.ndarray, box: Box | None, ok: bool, label: str = "") -> Image.Image:
    img = Image.fromarray(rgb)
    if box is not None:
        d = ImageDraw.Draw(img)
        colour = (22, 163, 74) if ok else (220, 38, 38)
        w = max(2, img.width // 200)
        d.rectangle([box.left, box.top, box.right, box.bottom], outline=colour, width=w)
        if label:
            d.rectangle([box.left, max(0, box.top - 22), box.left + 8 * len(label) + 8, box.top], fill=colour)
            d.text((box.left + 4, max(0, box.top - 19)), label, fill=(255, 255, 255))
    return img


def pct(n: int, d: int) -> str:
    return f"{100 * n / d:.0f}%" if d else "–"
