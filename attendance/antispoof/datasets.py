"""Loaders that turn anti-spoofing datasets into (feature, label) pairs.

Supported layouts
-----------------
CelebA-Spoof (https://github.com/ZhangYuanhan-AI/CelebA-Spoof)::

    CelebA_Spoof/Data/{train,test}/<subject>/{live,spoof}/<img>.(jpg|png)
                                                    <img>_BB.txt   # "x y w h score" on a 224x224 scale

Idiap Replay-Attack (https://www.idiap.ch/en/dataset/replayattack)::

    replayattack/{train,devel,test}/real/*.mov
    replayattack/{train,devel,test}/attack/{fixed,hand}/*.mov
    replayattack/face-locations/{train,devel,test}/...same path....face   # optional; "frame x y w h" per line

Your own photos (e.g. captured with the app's webcam)::

    my_data/{train,test}/{live,spoof}/*.jpg     or     my_data/{live,spoof}/*.jpg

Faces are cropped with the same 20% margin the live app uses. Where no box is
provided, dlib's detector finds the face.
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from ..face import Box, crop_face, get_engine, load_rgb
from .features import colour_lbp
from .model import LIVE, SPOOF

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}
VID_EXT = {".mov", ".mp4", ".avi"}


@dataclass(frozen=True)
class Item:
    path: str
    label: int
    source: str
    kind: str  # "celeba" | "replay" | "folder"


# ------------------------------------------------------------------ listing
def list_celeba(root: str | Path, split: str, max_per_class: int | None, seed: int = 0) -> list[Item]:
    base = Path(root) / "Data" / split
    if not base.exists():
        base = Path(root) / split  # allow pointing directly at .../Data
    if not base.exists():
        raise FileNotFoundError(f"CelebA-Spoof split not found under {root} (looked for Data/{split})")
    live, spoof = [], []
    for subject in base.iterdir():
        for name, bucket, label in (("live", live, LIVE), ("spoof", spoof, SPOOF)):
            d = subject / name
            if d.is_dir():
                bucket.extend(Item(str(p), label, f"celeba/{split}", "celeba")
                              for p in d.iterdir() if p.suffix.lower() in IMG_EXT)
    return _balance(live, spoof, max_per_class, seed)


def list_replay(root: str | Path, split: str) -> list[Item]:
    base = Path(root) / split
    if not base.exists():
        raise FileNotFoundError(f"Replay-Attack split not found: {base}")
    items = [Item(str(p), LIVE, f"replay/{split}", "replay")
             for p in sorted((base / "real").glob("*")) if p.suffix.lower() in VID_EXT]
    items += [Item(str(p), SPOOF, f"replay/{split}", "replay")
              for p in sorted((base / "attack").rglob("*")) if p.suffix.lower() in VID_EXT]
    return items


def list_folder(root: str | Path, split: str | None, max_per_class: int | None, seed: int = 0) -> list[Item]:
    base = Path(root)
    if split and (base / split).is_dir():
        base = base / split
    elif split and any((base / s).is_dir() for s in ("train", "test")):
        return []  # this split doesn't exist here
    live = [Item(str(p), LIVE, f"folder/{split or 'all'}", "folder")
            for p in sorted((base / "live").rglob("*")) if p.suffix.lower() in IMG_EXT]
    spoof = [Item(str(p), SPOOF, f"folder/{split or 'all'}", "folder")
             for p in sorted((base / "spoof").rglob("*")) if p.suffix.lower() in IMG_EXT]
    return _balance(live, spoof, max_per_class, seed)


def _balance(live: list[Item], spoof: list[Item], max_per_class: int | None, seed: int) -> list[Item]:
    rng = random.Random(seed)
    if max_per_class:
        live = rng.sample(live, min(max_per_class, len(live)))
        spoof = rng.sample(spoof, min(max_per_class, len(spoof)))
    return live + spoof


# ------------------------------------------------------------------ feature extraction
def _detect_crop(rgb: np.ndarray) -> np.ndarray | None:
    boxes = get_engine().detect(rgb, upsample=1)
    return crop_face(rgb, boxes[0]) if boxes else None


def _celeba_crop(path: Path) -> np.ndarray | None:
    rgb = load_rgb(path.read_bytes())
    bb = path.with_name(path.stem + "_BB.txt")
    if bb.exists():
        try:
            x, y, w, h = [float(v) for v in bb.read_text().split()[:4]]
            H, W = rgb.shape[:2]
            l, t = int(x * W / 224), int(y * H / 224)
            box = Box(l, t, l + int(w * W / 224), t + int(h * H / 224))
            if box.width > 16 and box.height > 16:
                return crop_face(rgb, box)
        except ValueError:
            pass
    return _detect_crop(rgb)


def _replay_face_file(video: Path) -> Path | None:
    parts = video.parts
    for i in range(len(parts) - 1, 0, -1):
        if parts[i] in ("train", "devel", "test"):
            cand = Path(*parts[:i], "face-locations", *parts[i:]).with_suffix(".face")
            if cand.exists():
                return cand
            break
    return None


def _replay_feats(path: Path, label: int, frame_step: int) -> list[tuple[np.ndarray, int]]:
    boxes: dict[int, Box] = {}
    face_file = _replay_face_file(path)
    if face_file:
        for line in face_file.read_text().splitlines():
            vals = line.split()
            if len(vals) >= 5:
                f, x, y, w, h = (int(float(v)) for v in vals[:5])
                if w > 0 and h > 0:
                    boxes[f] = Box(x, y, x + w, y + h)
    out = []
    cap = cv2.VideoCapture(str(path))
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % frame_step == 0:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            crop = crop_face(rgb, boxes[idx]) if idx in boxes else _detect_crop(rgb)
            if crop is not None:
                try:
                    out.append((colour_lbp(crop), label))
                except ValueError:
                    pass
        idx += 1
    cap.release()
    return out


def extract(item: Item, frame_step: int = 10) -> list[tuple[np.ndarray, int]]:
    """Features for one dataset item (a video yields several frames). Never raises."""
    try:
        path = Path(item.path)
        if item.kind == "replay":
            return _replay_feats(path, item.label, frame_step)
        crop = _celeba_crop(path) if item.kind == "celeba" else _detect_crop(load_rgb(path.read_bytes()))
        return [(colour_lbp(crop), item.label)] if crop is not None else []
    except Exception:
        return []


def extract_all(items: list[Item], frame_step: int = 10, n_jobs: int = -1, verbose: int = 5) -> tuple[np.ndarray, np.ndarray]:
    from joblib import Parallel, delayed

    results = Parallel(n_jobs=n_jobs, verbose=verbose)(delayed(extract)(it, frame_step) for it in items)
    pairs = [p for r in results for p in r]
    if not pairs:
        return np.empty((0, 0), np.float32), np.empty((0,), np.int64)
    X = np.stack([p[0] for p in pairs]).astype(np.float32)
    y = np.asarray([p[1] for p in pairs], dtype=np.int64)
    return X, y
