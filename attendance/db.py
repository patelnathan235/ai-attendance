"""Storage layer.

Two interchangeable backends expose the same tiny table API
(insert / select / update / delete with equality filters):

* ``SQLiteBackend``  – zero-setup local file, used by default and in tests.
* ``SupabaseBackend`` – hosted Postgres via supabase-py (run ``supabase_schema.sql`` first).

``Repository`` holds all domain logic on top of that API, so the app never
cares which backend is in use.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import secrets
import sqlite3
import string
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np

TABLES = ("users", "face_embeddings", "subjects", "enrollments", "sessions", "attendance", "attempts")

SQLITE_SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    email TEXT NOT NULL UNIQUE,
    role TEXT NOT NULL CHECK (role IN ('student', 'teacher')),
    student_id TEXT,
    password_hash TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS face_embeddings (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    embedding TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS subjects (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    code TEXT NOT NULL,
    name TEXT NOT NULL,
    teacher_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    join_code TEXT NOT NULL UNIQUE,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS enrollments (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    subject_id INTEGER NOT NULL REFERENCES subjects(id) ON DELETE CASCADE,
    student_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    created_at TEXT NOT NULL,
    UNIQUE (subject_id, student_id)
);
CREATE TABLE IF NOT EXISTS sessions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    subject_id INTEGER NOT NULL REFERENCES subjects(id) ON DELETE CASCADE,
    title TEXT,
    opened_at TEXT NOT NULL,
    closed_at TEXT,
    is_open INTEGER NOT NULL DEFAULT 1
);
CREATE TABLE IF NOT EXISTS attendance (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id INTEGER NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    student_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    marked_at TEXT NOT NULL,
    method TEXT NOT NULL,
    match_distance REAL,
    live_score REAL,
    UNIQUE (session_id, student_id)
);
CREATE TABLE IF NOT EXISTS attempts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id INTEGER REFERENCES sessions(id) ON DELETE CASCADE,
    student_id INTEGER REFERENCES users(id) ON DELETE SET NULL,
    at TEXT NOT NULL,
    result TEXT NOT NULL,
    detail TEXT,
    match_distance REAL,
    live_score REAL
);
"""


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class DuplicateError(Exception):
    """Raised when a unique constraint is violated."""


# --------------------------------------------------------------------------- backends
class SQLiteBackend:
    def __init__(self, path: str | Path):
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(self.path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON")
        self._conn.executescript(SQLITE_SCHEMA)
        self._conn.commit()

    @staticmethod
    def _check(table: str, keys: Iterable[str]) -> None:
        if table not in TABLES:
            raise ValueError(f"unknown table {table}")
        for k in keys:
            if not k.replace("_", "").isalnum():
                raise ValueError(f"bad column {k}")

    def insert(self, table: str, row: dict[str, Any]) -> dict[str, Any]:
        self._check(table, row)
        cols = ", ".join(row)
        qs = ", ".join("?" for _ in row)
        with self._lock:
            try:
                cur = self._conn.execute(f"INSERT INTO {table} ({cols}) VALUES ({qs})", tuple(row.values()))
                self._conn.commit()
            except sqlite3.IntegrityError as e:
                self._conn.rollback()
                if "UNIQUE" in str(e):
                    raise DuplicateError(str(e)) from e
                raise
            return dict(self._conn.execute(f"SELECT * FROM {table} WHERE id = ?", (cur.lastrowid,)).fetchone())

    def select(self, table: str, where: dict[str, Any] | None = None, order_by: str | None = None,
               desc: bool = False) -> list[dict[str, Any]]:
        where = where or {}
        self._check(table, list(where) + ([order_by] if order_by else []))
        sql = f"SELECT * FROM {table}"
        if where:
            sql += " WHERE " + " AND ".join(f"{k} IS ?" if v is None else f"{k} = ?" for k, v in where.items())
        if order_by:
            sql += f" ORDER BY {order_by} {'DESC' if desc else 'ASC'}"
        with self._lock:
            return [dict(r) for r in self._conn.execute(sql, tuple(where.values())).fetchall()]

    def update(self, table: str, where: dict[str, Any], values: dict[str, Any]) -> None:
        self._check(table, list(where) + list(values))
        sets = ", ".join(f"{k} = ?" for k in values)
        cond = " AND ".join(f"{k} = ?" for k in where)
        with self._lock:
            self._conn.execute(f"UPDATE {table} SET {sets} WHERE {cond}", tuple(values.values()) + tuple(where.values()))
            self._conn.commit()

    def delete(self, table: str, where: dict[str, Any]) -> None:
        if not where:
            raise ValueError("refusing to delete without a filter")
        self._check(table, where)
        cond = " AND ".join(f"{k} = ?" for k in where)
        with self._lock:
            self._conn.execute(f"DELETE FROM {table} WHERE {cond}", tuple(where.values()))
            self._conn.commit()


class SupabaseBackend:
    def __init__(self, url: str, key: str):
        from supabase import create_client  # imported lazily so SQLite users don't need it configured

        self.client = create_client(url, key)

    def insert(self, table: str, row: dict[str, Any]) -> dict[str, Any]:
        try:
            return self.client.table(table).insert(row).execute().data[0]
        except Exception as e:  # postgrest APIError
            if "duplicate key" in str(e) or "23505" in str(e):
                raise DuplicateError(str(e)) from e
            raise

    def select(self, table: str, where: dict[str, Any] | None = None, order_by: str | None = None,
               desc: bool = False) -> list[dict[str, Any]]:
        q = self.client.table(table).select("*")
        for k, v in (where or {}).items():
            q = q.is_(k, "null") if v is None else q.eq(k, v)
        if order_by:
            q = q.order(order_by, desc=desc)
        return q.execute().data

    def update(self, table: str, where: dict[str, Any], values: dict[str, Any]) -> None:
        q = self.client.table(table).update(values)
        for k, v in where.items():
            q = q.eq(k, v)
        q.execute()

    def delete(self, table: str, where: dict[str, Any]) -> None:
        if not where:
            raise ValueError("refusing to delete without a filter")
        q = self.client.table(table).delete()
        for k, v in where.items():
            q = q.eq(k, v)
        q.execute()


# --------------------------------------------------------------------------- passwords
def hash_password(password: str, *, iterations: int = 200_000) -> str:
    salt = os.urandom(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, iterations)
    return f"pbkdf2_sha256${iterations}${salt.hex()}${dk.hex()}"


def verify_password(password: str, stored: str) -> bool:
    try:
        _, iters, salt_hex, hash_hex = stored.split("$")
    except ValueError:
        return False
    dk = hashlib.pbkdf2_hmac("sha256", password.encode(), bytes.fromhex(salt_hex), int(iters))
    return hmac.compare_digest(dk.hex(), hash_hex)


def _join_code(n: int = 6) -> str:
    alphabet = "".join(c for c in string.ascii_uppercase + string.digits if c not in "O0I1L")
    return "".join(secrets.choice(alphabet) for _ in range(n))


# --------------------------------------------------------------------------- repository
class Repository:
    def __init__(self, backend: SQLiteBackend | SupabaseBackend):
        self.db = backend

    # ---- users
    def create_user(self, name: str, email: str, password: str, role: str, student_id: str | None = None) -> dict:
        if role not in ("student", "teacher"):
            raise ValueError("role must be 'student' or 'teacher'")
        if len(password) < 6:
            raise ValueError("password must be at least 6 characters")
        user = self.db.insert("users", {
            "name": name.strip(), "email": email.strip().lower(), "role": role,
            "student_id": (student_id or "").strip() or None,
            "password_hash": hash_password(password), "created_at": now_iso(),
        })
        return _public(user)

    def authenticate(self, email: str, password: str) -> dict | None:
        rows = self.db.select("users", {"email": email.strip().lower()})
        if rows and verify_password(password, rows[0]["password_hash"]):
            return _public(rows[0])
        return None

    def get_user(self, user_id: int) -> dict | None:
        rows = self.db.select("users", {"id": user_id})
        return _public(rows[0]) if rows else None

    # ---- faces
    def add_face_embedding(self, user_id: int, embedding: np.ndarray) -> None:
        self.db.insert("face_embeddings", {
            "user_id": user_id, "embedding": json.dumps([round(float(x), 6) for x in embedding]),
            "created_at": now_iso(),
        })

    def get_face_embeddings(self, user_ids: Iterable[int] | None = None) -> dict[int, list[np.ndarray]]:
        wanted = set(user_ids) if user_ids is not None else None
        out: dict[int, list[np.ndarray]] = {}
        if wanted is not None and len(wanted) == 1:
            rows = self.db.select("face_embeddings", {"user_id": next(iter(wanted))})
        else:
            rows = self.db.select("face_embeddings")
        for r in rows:
            if wanted is not None and r["user_id"] not in wanted:
                continue
            emb = r["embedding"]
            emb = json.loads(emb) if isinstance(emb, str) else emb
            out.setdefault(r["user_id"], []).append(np.asarray(emb, dtype=np.float64))
        return out

    def count_face_embeddings(self, user_id: int) -> int:
        return len(self.db.select("face_embeddings", {"user_id": user_id}))

    def clear_face_embeddings(self, user_id: int) -> None:
        self.db.delete("face_embeddings", {"user_id": user_id})

    # ---- subjects & enrollment
    def create_subject(self, teacher_id: int, code: str, name: str) -> dict:
        for _ in range(10):
            try:
                return self.db.insert("subjects", {
                    "code": code.strip().upper(), "name": name.strip(), "teacher_id": teacher_id,
                    "join_code": _join_code(), "created_at": now_iso(),
                })
            except DuplicateError:
                continue
        raise RuntimeError("could not generate a unique join code")

    def teacher_subjects(self, teacher_id: int) -> list[dict]:
        return self.db.select("subjects", {"teacher_id": teacher_id}, order_by="code")

    def get_subject(self, subject_id: int) -> dict | None:
        rows = self.db.select("subjects", {"id": subject_id})
        return rows[0] if rows else None

    def subject_by_join_code(self, join_code: str) -> dict | None:
        rows = self.db.select("subjects", {"join_code": join_code.strip().upper()})
        return rows[0] if rows else None

    def delete_subject(self, subject_id: int) -> None:
        self.db.delete("subjects", {"id": subject_id})

    def enroll(self, subject_id: int, student_id: int) -> bool:
        """Returns True if newly enrolled, False if already enrolled."""
        try:
            self.db.insert("enrollments", {"subject_id": subject_id, "student_id": student_id, "created_at": now_iso()})
            return True
        except DuplicateError:
            return False

    def unenroll(self, subject_id: int, student_id: int) -> None:
        self.db.delete("enrollments", {"subject_id": subject_id, "student_id": student_id})

    def student_subjects(self, student_id: int) -> list[dict]:
        ids = [e["subject_id"] for e in self.db.select("enrollments", {"student_id": student_id})]
        subs = [self.get_subject(i) for i in ids]
        return sorted([s for s in subs if s], key=lambda s: s["code"])

    def subject_students(self, subject_id: int) -> list[dict]:
        ids = [e["student_id"] for e in self.db.select("enrollments", {"subject_id": subject_id})]
        users = [self.get_user(i) for i in ids]
        return sorted([u for u in users if u], key=lambda u: u["name"].lower())

    # ---- sessions
    def open_session(self, subject_id: int, title: str | None = None) -> dict:
        existing = self.open_session_for(subject_id)
        if existing:
            return existing
        return self.db.insert("sessions", {
            "subject_id": subject_id, "title": (title or "").strip() or None,
            "opened_at": now_iso(), "closed_at": None, "is_open": True,
        })

    def close_session(self, session_id: int) -> None:
        self.db.update("sessions", {"id": session_id}, {"is_open": False, "closed_at": now_iso()})

    def open_session_for(self, subject_id: int) -> dict | None:
        rows = self.db.select("sessions", {"subject_id": subject_id, "is_open": True})
        return rows[0] if rows else None

    def subject_sessions(self, subject_id: int) -> list[dict]:
        return self.db.select("sessions", {"subject_id": subject_id}, order_by="opened_at")

    def get_session(self, session_id: int) -> dict | None:
        rows = self.db.select("sessions", {"id": session_id})
        return rows[0] if rows else None

    # ---- attendance
    def mark_attendance(self, session_id: int, student_id: int, method: str,
                        match_distance: float | None = None, live_score: float | None = None) -> bool:
        """Returns True if newly marked, False if the student was already marked present."""
        session = self.get_session(session_id)
        if not session:
            raise ValueError("session not found")
        if not session["is_open"] and method != "manual":
            raise ValueError("this attendance session is closed")
        if not self.db.select("enrollments", {"subject_id": session["subject_id"], "student_id": student_id}):
            raise ValueError("student is not enrolled in this subject")
        try:
            self.db.insert("attendance", {
                "session_id": session_id, "student_id": student_id, "marked_at": now_iso(), "method": method,
                "match_distance": None if match_distance is None else float(match_distance),
                "live_score": None if live_score is None else float(live_score),
            })
            return True
        except DuplicateError:
            return False

    def unmark_attendance(self, session_id: int, student_id: int) -> None:
        self.db.delete("attendance", {"session_id": session_id, "student_id": student_id})

    def session_attendance(self, session_id: int) -> list[dict]:
        return self.db.select("attendance", {"session_id": session_id}, order_by="marked_at")

    def student_attendance(self, student_id: int) -> list[dict]:
        return self.db.select("attendance", {"student_id": student_id})

    def log_attempt(self, session_id: int | None, student_id: int | None, result: str, detail: str = "",
                    match_distance: float | None = None, live_score: float | None = None) -> None:
        self.db.insert("attempts", {
            "session_id": session_id, "student_id": student_id, "at": now_iso(), "result": result, "detail": detail,
            "match_distance": None if match_distance is None else float(match_distance),
            "live_score": None if live_score is None else float(live_score),
        })

    def session_attempts(self, session_id: int) -> list[dict]:
        return self.db.select("attempts", {"session_id": session_id}, order_by="at", desc=True)

    # ---- reporting
    def attendance_matrix(self, subject_id: int) -> tuple[list[dict], list[dict], set[tuple[int, int]]]:
        """(students, sessions, {(session_id, student_id) present})"""
        students = self.subject_students(subject_id)
        sessions = self.subject_sessions(subject_id)
        present: set[tuple[int, int]] = set()
        for s in sessions:
            for a in self.session_attendance(s["id"]):
                present.add((s["id"], a["student_id"]))
        return students, sessions, present


def _public(user: dict) -> dict:
    return {k: v for k, v in user.items() if k != "password_hash"}


def make_repository(settings) -> Repository:
    if settings.use_supabase:
        return Repository(SupabaseBackend(settings.supabase_url, settings.supabase_key))
    return Repository(SQLiteBackend(settings.sqlite_path))
