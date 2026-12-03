"""Attendance workflows: enrolment photos, student self check-in, classroom kiosk.

Every check-in runs the same pipeline:

    photo → detect exactly one face → anti-spoofing (P(live) ≥ threshold)
          → 128-d embedding → match against enrolled embeddings → record
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from .antispoof.model import SpoofModel
from .config import Settings
from .db import Repository
from .face import Box, best_match, crop_face, get_engine, load_rgb, verify

MIN_FACE_PX = 80  # faces smaller than this are too far from the camera to trust


@lru_cache(maxsize=4)
def _load_spoof_model(path: str, mtime: float) -> SpoofModel | None:  # mtime busts the cache after retraining
    return SpoofModel.load(path)


def get_spoof_model(settings: Settings) -> SpoofModel | None:
    p = Path(settings.spoof_model_path)
    return _load_spoof_model(str(p), p.stat().st_mtime) if p.exists() else None


@dataclass
class Analysis:
    ok: bool
    message: str
    rgb: np.ndarray | None = None
    box: Box | None = None
    n_faces: int = 0
    embedding: np.ndarray | None = None
    live_score: float | None = None
    is_live: bool | None = None  # None = no anti-spoofing model available


def analyze(image: bytes | np.ndarray, settings: Settings, *, check_liveness: bool = True) -> Analysis:
    rgb = load_rgb(image)
    engine = get_engine()
    boxes = engine.detect(rgb)
    if not boxes:
        return Analysis(False, "No face found. Face the camera in good, even light.", rgb)
    if len(boxes) > 1 and boxes[1].area > 0.4 * boxes[0].area:
        return Analysis(False, f"{len(boxes)} faces in view. Only one person should be in the photo.", rgb, boxes[0], len(boxes))
    box = boxes[0]
    if min(box.width, box.height) < MIN_FACE_PX:
        return Analysis(False, "Face is too small. Move closer to the camera.", rgb, box, len(boxes))

    a = Analysis(True, "ok", rgb, box, len(boxes))
    if check_liveness:
        model = get_spoof_model(settings)
        if model is not None:
            a.live_score = model.live_probability(crop_face(rgb, box))
            threshold = settings.spoof_threshold if settings.spoof_threshold >= 0 else model.threshold
            a.is_live = a.live_score >= threshold
            if not a.is_live:
                a.ok = False
                a.message = "Possible spoof detected (photo or screen). Use your real face, not a picture."
                return a
        elif settings.require_antispoof:
            a.ok = False
            a.message = "Anti-spoofing model is not trained yet, so check-in is disabled. Ask your teacher."
            return a
    a.embedding = engine.encode(rgb, box)
    return a


# ---------------------------------------------------------------------------- enrolment
def add_enrollment_photo(repo: Repository, settings: Settings, user_id: int, image: bytes) -> Analysis:
    a = analyze(image, settings, check_liveness=True)
    if not a.ok:
        return a
    existing = repo.get_face_embeddings([user_id]).get(user_id, [])
    if existing:
        m = verify(a.embedding, existing, settings.face_match_threshold + 0.1)
        if not m.accepted:
            a.ok = False
            a.message = (f"This face doesn't look like your other enrolment photos (distance {m.distance:.2f}). "
                         "If you want to start over, clear your photos first.")
            return a
    # Block registering a face that already belongs to another student (proxy accounts).
    others = {k: v for k, v in repo.get_face_embeddings().items() if k != user_id}
    clash = best_match(a.embedding, others, settings.face_match_threshold - 0.05)
    if clash.accepted:
        a.ok = False
        a.message = "This face is already enrolled under another account."
        return a
    repo.add_face_embedding(user_id, a.embedding)
    a.message = "Photo added."
    return a


# ---------------------------------------------------------------------------- check-in
@dataclass
class CheckIn:
    ok: bool
    message: str
    student: dict | None = None
    distance: float | None = None
    live_score: float | None = None
    already: bool = False


def student_check_in(repo: Repository, settings: Settings, session_id: int, student: dict, image: bytes) -> CheckIn:
    """Student marks themselves on their own device: 1:1 verification against their own face."""
    sid = student["id"]
    enrolled = repo.get_face_embeddings([sid]).get(sid, [])
    if not enrolled:
        return CheckIn(False, "You haven't enrolled your face yet. Go to 'My face' first.")
    a = analyze(image, settings)
    if not a.ok:
        repo.log_attempt(session_id, sid, "spoof" if a.is_live is False else "rejected", a.message, None, a.live_score)
        return CheckIn(False, a.message, live_score=a.live_score)
    m = verify(a.embedding, enrolled, settings.face_match_threshold)
    if not m.accepted:
        repo.log_attempt(session_id, sid, "no_match", "face did not match the logged-in student", m.distance, a.live_score)
        return CheckIn(False, "Face doesn't match the enrolled face for this account.", distance=m.distance,
                       live_score=a.live_score)
    try:
        new = repo.mark_attendance(session_id, sid, "self", m.distance, a.live_score)
    except ValueError as e:
        return CheckIn(False, str(e))
    repo.log_attempt(session_id, sid, "present", "self check-in", m.distance, a.live_score)
    return CheckIn(True, "You're marked present." if new else "You were already marked present.",
                   student, m.distance, a.live_score, already=not new)


def kiosk_check_in(repo: Repository, settings: Settings, session_id: int, image: bytes) -> CheckIn:
    """Teacher's classroom device: 1:N identification among students enrolled in the subject."""
    session = repo.get_session(session_id)
    roster = {s["id"]: s for s in repo.subject_students(session["subject_id"])}
    known = repo.get_face_embeddings(roster.keys())
    if not known:
        return CheckIn(False, "No enrolled student in this subject has registered a face yet.")
    a = analyze(image, settings)
    if not a.ok:
        repo.log_attempt(session_id, None, "spoof" if a.is_live is False else "rejected", a.message, None, a.live_score)
        return CheckIn(False, a.message, live_score=a.live_score)
    m = best_match(a.embedding, known, settings.face_match_threshold)
    if not m.accepted:
        repo.log_attempt(session_id, None, "unknown", "no enrolled student matched", m.distance, a.live_score)
        return CheckIn(False, "Face not recognised as a student enrolled in this subject.", distance=m.distance,
                       live_score=a.live_score)
    student = roster[m.user_id]
    new = repo.mark_attendance(session_id, student["id"], "kiosk", m.distance, a.live_score)
    repo.log_attempt(session_id, student["id"], "present", "kiosk", m.distance, a.live_score)
    return CheckIn(True, f"{student['name']} marked present." if new else f"{student['name']} was already marked present.",
                   student, m.distance, a.live_score, already=not new)
