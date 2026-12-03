"""Face detection, embedding and matching with dlib.

Uses dlib's HOG face detector, the 5-point landmark model for alignment, and
the ResNet face-recognition model (128-d embeddings, 99.38% on LFW). Model
files come from the ``face_recognition_models`` package, so nothing has to be
downloaded by hand.
"""
from __future__ import annotations

import io
from dataclasses import dataclass
from functools import lru_cache
import importlib.util
from pathlib import Path

import dlib
import numpy as np
from PIL import Image, ImageOps

MAX_DETECT_SIDE = 800  # downscale large photos before detection for speed


@dataclass
class Box:
    left: int
    top: int
    right: int
    bottom: int

    @property
    def width(self) -> int:
        return self.right - self.left

    @property
    def height(self) -> int:
        return self.bottom - self.top

    @property
    def area(self) -> int:
        return max(0, self.width) * max(0, self.height)

    def to_dlib(self) -> dlib.rectangle:
        return dlib.rectangle(self.left, self.top, self.right, self.bottom)


def load_rgb(data: bytes | Image.Image | np.ndarray) -> np.ndarray:
    """Bytes / PIL / array → HxWx3 uint8 RGB, with EXIF rotation applied."""
    if isinstance(data, np.ndarray):
        arr = data
        if arr.ndim == 2:
            arr = np.stack([arr] * 3, axis=-1)
        return np.ascontiguousarray(arr[..., :3].astype(np.uint8))
    img = Image.open(io.BytesIO(data)) if isinstance(data, (bytes, bytearray)) else data
    img = ImageOps.exif_transpose(img).convert("RGB")
    return np.asarray(img, dtype=np.uint8).copy()


def _model_file(name: str) -> str:
    # Located directly rather than via face_recognition_models' helpers, which need the
    # removed setuptools ``pkg_resources`` module.
    # find_spec locates the package without executing its __init__.
    spec = importlib.util.find_spec("face_recognition_models")
    if spec is None or not spec.submodule_search_locations:
        raise ImportError("Install the dlib face models: pip install face_recognition_models")
    return str(Path(next(iter(spec.submodule_search_locations))) / "models" / name)


class FaceEngine:
    def __init__(self) -> None:
        self.detector = dlib.get_frontal_face_detector()
        self.shape_predictor = dlib.shape_predictor(_model_file("shape_predictor_5_face_landmarks.dat"))
        self.encoder = dlib.face_recognition_model_v1(_model_file("dlib_face_recognition_resnet_model_v1.dat"))

    # ---- detection
    def detect(self, rgb: np.ndarray, upsample: int = 1) -> list[Box]:
        h, w = rgb.shape[:2]
        scale = min(1.0, MAX_DETECT_SIDE / max(h, w))
        small = rgb
        if scale < 1.0:
            small = np.asarray(Image.fromarray(rgb).resize((int(w * scale), int(h * scale)), Image.BILINEAR))
        rects = self.detector(small, upsample)
        boxes = [
            Box(
                max(0, int(r.left() / scale)), max(0, int(r.top() / scale)),
                min(w, int(r.right() / scale)), min(h, int(r.bottom() / scale)),
            )
            for r in rects
        ]
        return sorted(boxes, key=lambda b: b.area, reverse=True)

    # ---- embedding
    def encode(self, rgb: np.ndarray, box: Box, jitters: int = 1) -> np.ndarray:
        shape = self.shape_predictor(rgb, box.to_dlib())
        return np.asarray(self.encoder.compute_face_descriptor(rgb, shape, jitters), dtype=np.float64)


@lru_cache(maxsize=1)
def get_engine() -> FaceEngine:
    return FaceEngine()


def crop_face(rgb: np.ndarray, box: Box, margin: float = 0.2) -> np.ndarray:
    """Crop a face with a margin around the box (used by the anti-spoofing model)."""
    h, w = rgb.shape[:2]
    mx, my = int(box.width * margin), int(box.height * margin)
    l, t = max(0, box.left - mx), max(0, box.top - my)
    r, b = min(w, box.right + mx), min(h, box.bottom + my)
    return rgb[t:b, l:r]


@dataclass
class Match:
    user_id: int | None
    distance: float
    accepted: bool


def best_match(embedding: np.ndarray, known: dict[int, list[np.ndarray]], threshold: float) -> Match:
    """1:N identification — closest enrolled person by min Euclidean distance."""
    best_id, best_d = None, float("inf")
    for uid, embs in known.items():
        if not embs:
            continue
        d = float(np.min(np.linalg.norm(np.stack(embs) - embedding, axis=1)))
        if d < best_d:
            best_id, best_d = uid, d
    return Match(best_id, best_d, best_id is not None and best_d <= threshold)


def verify(embedding: np.ndarray, enrolled: list[np.ndarray], threshold: float) -> Match:
    """1:1 verification against one person's enrolled embeddings."""
    if not enrolled:
        return Match(None, float("inf"), False)
    d = float(np.min(np.linalg.norm(np.stack(enrolled) - embedding, axis=1)))
    return Match(None, d, d <= threshold)
