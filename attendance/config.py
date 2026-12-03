"""Central configuration.

Values come from environment variables (or Streamlit secrets, which the app
copies into the environment at start-up). Everything has a sensible default so
the app runs locally with zero setup.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _env(name: str, default: str | None = None) -> str | None:
    value = os.environ.get(name)
    return value if value not in (None, "") else default


@dataclass(frozen=True)
class Settings:
    # Storage: Supabase if both URL and KEY are set, otherwise local SQLite.
    supabase_url: str | None
    supabase_key: str | None
    sqlite_path: Path

    # Face recognition: dlib 128-d embeddings, Euclidean distance.
    # 0.6 is dlib's published threshold; 0.5 is stricter (fewer false accepts).
    face_match_threshold: float
    enrollment_min_photos: int

    # Anti-spoofing
    spoof_model_path: Path
    spoof_threshold: float          # P(live) must be >= this to accept; <0 = model's own threshold
    require_antispoof: bool         # if True, refuse attendance when no model is trained

    # Misc
    app_base_url: str               # used inside enrollment QR codes
    teacher_signup_code: str | None  # if set, required to register as a teacher

    @property
    def use_supabase(self) -> bool:
        return bool(self.supabase_url and self.supabase_key)


def load_settings() -> Settings:
    return Settings(
        supabase_url=_env("SUPABASE_URL"),
        supabase_key=_env("SUPABASE_KEY"),
        sqlite_path=Path(_env("SQLITE_PATH", str(ROOT / "data" / "attendance.db"))),
        face_match_threshold=float(_env("FACE_MATCH_THRESHOLD", "0.5")),
        enrollment_min_photos=int(_env("ENROLLMENT_MIN_PHOTOS", "3")),
        spoof_model_path=Path(_env("SPOOF_MODEL_PATH", str(ROOT / "models" / "antispoof.joblib"))),
        # -1 → use the threshold learned during training (EER point on validation data)
        spoof_threshold=float(_env("SPOOF_THRESHOLD", "-1")),
        require_antispoof=_env("REQUIRE_ANTISPOOF", "false").lower() in ("1", "true", "yes"),
        app_base_url=_env("APP_BASE_URL", "http://localhost:8501").rstrip("/"),
        teacher_signup_code=_env("TEACHER_SIGNUP_CODE"),
    )
