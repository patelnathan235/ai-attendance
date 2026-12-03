"""End-to-end tests. Uses scikit-image's 'astronaut' photo as a real face."""
from __future__ import annotations

import io
import sys
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image
from skimage import data

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from attendance import service  # noqa: E402
from attendance.antispoof.features import FEATURE_DIM, colour_lbp  # noqa: E402
from attendance.antispoof.model import SpoofModel, build_classifier, pad_metrics  # noqa: E402
from attendance.config import load_settings  # noqa: E402
from attendance.db import Repository, SQLiteBackend, verify_password, hash_password  # noqa: E402
from attendance.face import best_match, get_engine  # noqa: E402
from attendance.ui_helpers import decode_join_code, join_url, qr_png  # noqa: E402


def face_img(brightness: float = 1.0, shift: int = 0) -> np.ndarray:
    """Upper half of the astronaut image: exactly one face."""
    img = data.astronaut()[:300, 60 + shift:360 + shift].astype(np.float32) * brightness
    return np.clip(img, 0, 255).astype(np.uint8)


def jpeg(rgb: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="JPEG", quality=92)
    return buf.getvalue()


def fake_print_attack(rgb: np.ndarray, seed: int) -> np.ndarray:
    """Crude simulated recapture: blur, colour cast, halftone dots, low contrast."""
    rng = np.random.default_rng(seed)
    x = cv2.GaussianBlur(rgb, (5, 5), 1.5).astype(np.float32)
    x = x * 0.7 + 50 + np.array([10, -5, -15]) * rng.uniform(0.5, 1.5)
    yy, xx = np.mgrid[: x.shape[0], : x.shape[1]]
    x += (np.sin(xx * 1.3) * np.sin(yy * 1.3) * 18)[..., None]
    return np.clip(x, 0, 255).astype(np.uint8)


@pytest.fixture()
def repo(tmp_path):
    return Repository(SQLiteBackend(tmp_path / "t.db"))


@pytest.fixture()
def settings(tmp_path):
    return replace(load_settings(), spoof_model_path=tmp_path / "none.joblib", require_antispoof=False)


# ------------------------------------------------------------------ storage
def test_passwords():
    h = hash_password("secret123")
    assert verify_password("secret123", h) and not verify_password("nope", h)


def test_repository_flow(repo):
    t = repo.create_user("Teach", "t@x.edu", "pw1234", "teacher")
    s = repo.create_user("Stu", "S@x.edu", "pw1234", "student", "1001")
    assert repo.authenticate("s@x.edu", "pw1234")["id"] == s["id"]
    assert repo.authenticate("s@x.edu", "bad") is None
    subj = repo.create_subject(t["id"], "cs101", "Intro")
    assert subj["code"] == "CS101" and len(subj["join_code"]) == 6
    assert repo.subject_by_join_code(subj["join_code"].lower())["id"] == subj["id"]
    assert repo.enroll(subj["id"], s["id"]) and not repo.enroll(subj["id"], s["id"])
    sess = repo.open_session(subj["id"], "W1")
    assert repo.open_session(subj["id"])["id"] == sess["id"]  # only one open session per subject
    assert repo.mark_attendance(sess["id"], s["id"], "self")
    assert not repo.mark_attendance(sess["id"], s["id"], "self")  # no double marking
    repo.close_session(sess["id"])
    with pytest.raises(ValueError):
        repo.mark_attendance(sess["id"], s["id"], "self")
    students, sessions, present = repo.attendance_matrix(subj["id"])
    assert len(students) == 1 and len(sessions) == 1 and (sess["id"], s["id"]) in present


def test_not_enrolled_cannot_mark(repo):
    t = repo.create_user("T", "t@x", "pw1234", "teacher")
    s = repo.create_user("S", "s@x", "pw1234", "student")
    subj = repo.create_subject(t["id"], "A", "A")
    sess = repo.open_session(subj["id"])
    with pytest.raises(ValueError):
        repo.mark_attendance(sess["id"], s["id"], "self")


# ------------------------------------------------------------------ face + qr
def test_face_embedding_and_match():
    e = get_engine()
    a, b = face_img(), face_img(0.8, 10)
    ea = e.encode(a, e.detect(a)[0])
    eb = e.encode(b, e.detect(b)[0])
    assert ea.shape == (128,)
    assert np.linalg.norm(ea - eb) < 0.4  # same person, different lighting/crop
    rnd = np.random.default_rng(0).normal(0, 0.1, (3, 128))
    m = best_match(eb, {1: [ea], 2: list(rnd)}, 0.5)
    assert m.user_id == 1 and m.accepted


def test_qr_roundtrip():
    png = qr_png(join_url("http://localhost:8501", "K7Q4XP"))
    assert decode_join_code(png) == "K7Q4XP"


# ------------------------------------------------------------------ anti-spoofing
def test_features_and_metrics():
    f = colour_lbp(face_img())
    assert f.shape == (FEATURE_DIM,) and np.isclose(f.sum(), 12.0)
    m = pad_metrics(np.array([1, 1, 0, 0]), np.array([0.9, 0.3, 0.2, 0.6]), 0.5)
    assert m["APCER"] == 0.5 and m["BPCER"] == 0.5 and m["ACER"] == 0.5


def test_train_script_end_to_end(tmp_path, repo, settings):
    folder = tmp_path / "photos"
    for split, n in (("train", 30), ("test", 10)):
        (folder / split / "live").mkdir(parents=True)
        (folder / split / "spoof").mkdir(parents=True)
        rng = np.random.default_rng(1 if split == "train" else 2)
        for i in range(n):
            live = face_img(rng.uniform(0.75, 1.15), int(rng.integers(-20, 20)))
            Image.fromarray(live).save(folder / split / "live" / f"{i}.jpg", quality=92)
            Image.fromarray(fake_print_attack(live, i)).save(folder / split / "spoof" / f"{i}.jpg", quality=92)

    sys.path.insert(0, str(ROOT / "scripts"))
    import train_antispoof

    out = tmp_path / "antispoof.joblib"
    rc = train_antispoof.main(["--folder", str(folder), "--out", str(out), "--cache-dir", str(tmp_path / "c"),
                               "--jobs", "1"])
    assert rc == 0 and out.exists()
    model = SpoofModel.load(out)
    assert model.metrics["test"]["Own photos test"]["ACER"] <= 0.2

    # full check-in pipeline with the trained model
    s2 = replace(settings, spoof_model_path=out)
    t = repo.create_user("T", "t@x", "pw1234", "teacher")
    stu = repo.create_user("S", "s@x", "pw1234", "student")
    subj = repo.create_subject(t["id"], "A", "A")
    repo.enroll(subj["id"], stu["id"])
    for b in (1.0, 0.9, 1.1):
        assert service.add_enrollment_photo(repo, s2, stu["id"], jpeg(face_img(b))).ok
    sess = repo.open_session(subj["id"])

    spoof = service.kiosk_check_in(repo, s2, sess["id"], jpeg(fake_print_attack(face_img(), 99)))
    assert not spoof.ok and "spoof" in spoof.message.lower()
    ok = service.kiosk_check_in(repo, s2, sess["id"], jpeg(face_img(0.95, 5)))
    assert ok.ok and ok.student["id"] == stu["id"]
    assert any(a["result"] == "spoof" for a in repo.session_attempts(sess["id"]))


def test_student_check_in_rejects_other_face(repo, settings):
    t = repo.create_user("T", "t@x", "pw1234", "teacher")
    stu = repo.create_user("S", "s@x", "pw1234", "student")
    subj = repo.create_subject(t["id"], "A", "A")
    repo.enroll(subj["id"], stu["id"])
    sess = repo.open_session(subj["id"])
    # someone else's embedding enrolled for this account → the astronaut must not match
    repo.add_face_embedding(stu["id"], np.random.default_rng(3).normal(0, 0.1, 128))
    r = service.student_check_in(repo, settings, sess["id"], stu, jpeg(face_img()))
    assert not r.ok and r.distance > settings.face_match_threshold


def test_classifiers_build():
    X = np.random.default_rng(0).normal(size=(40, FEATURE_DIM))
    y = np.r_[np.ones(20), np.zeros(20)].astype(int)
    X[y == 1] += 0.5
    for kind in ("svm", "rf", "logreg"):
        assert build_classifier(kind).fit(X, y).score(X, y) > 0.9
