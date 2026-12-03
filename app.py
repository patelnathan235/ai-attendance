"""AI-Assisted Attendance System — Streamlit app.

Run:  streamlit run app.py
"""
from __future__ import annotations

import os

import pandas as pd
import streamlit as st

# Copy Streamlit secrets (e.g. SUPABASE_URL / SUPABASE_KEY) into the environment before loading settings.
try:
    for _k, _v in st.secrets.items():
        if isinstance(_v, (str, int, float, bool)):
            os.environ.setdefault(_k, str(_v))
except Exception:
    pass

from attendance import service  # noqa: E402
from attendance.config import load_settings  # noqa: E402
from attendance.db import DuplicateError, make_repository  # noqa: E402
from attendance.ui_helpers import annotate, decode_join_code, fmt_time, join_url, pct, qr_png  # noqa: E402

st.set_page_config(page_title="AI Attendance", page_icon="🎓", layout="wide")

settings = load_settings()


@st.cache_resource
def get_repo():
    return make_repository(settings)


repo = get_repo()

# A join code arriving via the QR link (?join=ABC123) is kept until the student is logged in.
if "join" in st.query_params:
    st.session_state["pending_join"] = st.query_params["join"].strip().upper()


def user() -> dict | None:
    return st.session_state.get("user")


def bump(key: str) -> str:
    """Return a fresh widget key so a camera widget clears after use."""
    st.session_state[key] = st.session_state.get(key, 0) + 1
    return f"{key}_{st.session_state[key]}"


def cam_key(key: str) -> str:
    return f"{key}_{st.session_state.get(key, 0)}"


def handle_capture(key: str, data: bytes | list[bytes] | None, fn) -> None:
    """Process a captured photo once, store the result, reset the widget, rerun.

    Resetting the camera/uploader key after processing means the same photo is
    never processed twice, and the next photo goes into a fresh widget.
    """
    if not data:
        return
    st.session_state[f"{key}_result"] = fn(data)
    bump(key)
    st.rerun()


def last_result(key: str):
    return st.session_state.get(f"{key}_result")


def check_in_feedback(res: service.CheckIn) -> None:
    detail = []
    if res.distance is not None:
        detail.append(f"face distance {res.distance:.2f} (≤ {settings.face_match_threshold} matches)")
    if res.live_score is not None:
        detail.append(f"liveness {res.live_score:.2f}")
    (st.success if res.ok else st.error)(res.message, icon="✅" if res.ok else "⛔")
    if detail:
        st.caption(" · ".join(detail))


# ============================================================================ auth
def login_page():
    st.title("🎓 AI-Assisted Attendance System")
    st.caption("Face recognition + anti-spoofing attendance for classrooms")
    if st.session_state.get("pending_join"):
        st.info(f"Log in or create a student account to join subject **{st.session_state['pending_join']}**.")

    tab_login, tab_reg = st.tabs(["Log in", "Create account"])
    with tab_login:
        with st.form("login"):
            email = st.text_input("Email")
            pw = st.text_input("Password", type="password")
            if st.form_submit_button("Log in", type="primary"):
                u = repo.authenticate(email, pw)
                if u:
                    st.session_state["user"] = u
                    st.rerun()
                st.error("Wrong email or password.")
    with tab_reg:
        with st.form("register"):
            role = st.radio("I am a", ["student", "teacher"], horizontal=True)
            name = st.text_input("Full name")
            email = st.text_input("Email", key="reg_email")
            sid = st.text_input("Student ID (students only)")
            pw = st.text_input("Password (6+ characters)", type="password", key="reg_pw")
            code = st.text_input("Teacher sign-up code", type="password") if settings.teacher_signup_code else ""
            if st.form_submit_button("Create account", type="primary"):
                if not name.strip() or "@" not in email:
                    st.error("Enter your name and a valid email.")
                elif role == "teacher" and settings.teacher_signup_code and code != settings.teacher_signup_code:
                    st.error("Teacher sign-up code is incorrect.")
                else:
                    try:
                        st.session_state["user"] = repo.create_user(name, email, pw, role, sid if role == "student" else None)
                        st.rerun()
                    except DuplicateError:
                        st.error("An account with that email already exists.")
                    except ValueError as e:
                        st.error(str(e))


def logout():
    st.session_state.clear()
    st.query_params.clear()
    st.rerun()


# ============================================================================ student pages
def student_home():
    u = user()
    st.title(f"Hi, {u['name'].split()[0]} 👋")
    n_faces = repo.count_face_embeddings(u["id"])
    if n_faces < settings.enrollment_min_photos:
        st.warning(f"Your face isn't fully enrolled yet ({n_faces}/{settings.enrollment_min_photos} photos). "
                   "Open **My face** to finish.", icon="📸")
    subjects = repo.student_subjects(u["id"])
    if not subjects:
        st.info("You haven't joined any subjects. Scan your teacher's QR code or open **Join subject**.")
        return
    mine = {a["session_id"] for a in repo.student_attendance(u["id"])}
    rows = []
    for s in subjects:
        sessions = [x for x in repo.subject_sessions(s["id"]) if not x["is_open"]]
        attended = sum(1 for x in sessions if x["id"] in mine)
        open_s = repo.open_session_for(s["id"])
        rows.append({"Subject": f"{s['code']} — {s['name']}", "Sessions held": len(sessions), "Attended": attended,
                     "Attendance": pct(attended, len(sessions)),
                     "Now": ("🟢 open — checked in" if open_s and open_s["id"] in mine else
                             "🟢 open — check in now" if open_s else "")})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")


def student_face():
    u = user()
    st.title("📸 My face")
    n = repo.count_face_embeddings(u["id"])
    need = settings.enrollment_min_photos
    st.progress(min(1.0, n / need), text=f"{n} of {need} enrolment photos")
    st.caption("Take a few photos with slightly different angles and lighting. One person per photo, "
               "face clearly visible, no hat or sunglasses.")

    c1, c2 = st.columns([3, 2])
    with c1:
        shot = st.camera_input("Take an enrolment photo", key=cam_key("enrol"))
        up = st.file_uploader("…or upload photos", type=["jpg", "jpeg", "png"], accept_multiple_files=True,
                              key=cam_key("enrol") + "_up")
    images = [f.getvalue() for f in ([shot] if shot else []) + list(up or [])]
    handle_capture("enrol", images, lambda imgs: [
        service.add_enrollment_photo(repo, settings, u["id"], b) for b in imgs])
    with c2:
        for a in last_result("enrol") or []:
            if a.rgb is not None:
                st.image(annotate(a.rgb, a.box, a.ok), width="stretch")
            (st.success if a.ok else st.error)(a.message)

    if n:
        with st.expander("Start over"):
            if st.button("Delete all my enrolment photos", type="secondary"):
                repo.clear_face_embeddings(u["id"])
                st.rerun()
    st.caption("Only a 128-number face embedding is stored, not the photo itself.")


def student_join():
    u = user()
    st.title("➕ Join a subject")
    pending = st.session_state.pop("pending_join", None)
    if pending:
        st.query_params.clear()
        _do_join(u, pending)

    code = st.text_input("Join code from your teacher", max_chars=12, placeholder="e.g. K7Q4XP")
    if st.button("Join", type="primary") and code:
        _do_join(u, code)

    with st.expander("Scan the QR code with this device's camera"):
        qr = st.camera_input("Point the camera at the QR code", key=cam_key("qr"))
        handle_capture("qr", qr.getvalue() if qr else None, lambda b: decode_join_code(b) or "")
        if "qr_result" in st.session_state:
            found = st.session_state.pop("qr_result")
            if found:
                _do_join(u, found)
            else:
                st.error("Couldn't read a QR code. Hold it closer and steadier.")
    st.caption("Tip: on a phone you can also scan the QR with the normal camera app; it opens this site and joins automatically.")


def _do_join(u: dict, code: str):
    s = repo.subject_by_join_code(code)
    if not s:
        st.error(f"No subject with code {code.upper()}.")
    elif repo.enroll(s["id"], u["id"]):
        st.success(f"Joined **{s['code']} — {s['name']}**.")
    else:
        st.info(f"You're already in {s['code']}.")


def student_check_in():
    u = user()
    st.title("✅ Check in")
    open_subjects = [(s, repo.open_session_for(s["id"])) for s in repo.student_subjects(u["id"])]
    open_subjects = [(s, sess) for s, sess in open_subjects if sess]
    if not open_subjects:
        st.info("None of your subjects has attendance open right now.")
        return
    labels = {f"{s['code']} — {s['name']}": (s, sess) for s, sess in open_subjects}
    choice = st.selectbox("Subject", list(labels))
    subj, sess = labels[choice]
    if any(a["student_id"] == u["id"] for a in repo.session_attendance(sess["id"])):
        st.success(f"You're already marked present for {subj['code']} (session opened {fmt_time(sess['opened_at'])}).")
        return
    k = f"checkin_{sess['id']}"
    res = last_result(k)
    if res is not None:
        check_in_feedback(res)
    shot = st.camera_input("Look at the camera", key=cam_key(k))
    with st.spinner("Verifying…"):
        handle_capture(k, shot.getvalue() if shot else None,
                       lambda b: service.student_check_in(repo, settings, sess["id"], u, b))


def student_history():
    u = user()
    st.title("📅 My attendance")
    mine = {a["session_id"]: a for a in repo.student_attendance(u["id"])}
    rows = []
    for s in repo.student_subjects(u["id"]):
        for sess in repo.subject_sessions(s["id"]):
            a = mine.get(sess["id"])
            rows.append({"Subject": s["code"], "Session": sess["title"] or fmt_time(sess["opened_at"]),
                         "Date": fmt_time(sess["opened_at"]),
                         "Status": "Present" if a else ("Open" if sess["is_open"] else "Absent"),
                         "Marked at": fmt_time(a["marked_at"]) if a else "", "How": a["method"] if a else ""})
    if not rows:
        st.info("No sessions yet.")
        return
    st.dataframe(pd.DataFrame(rows).sort_values("Date", ascending=False), hide_index=True, width="stretch")


# ============================================================================ teacher pages
def teacher_home():
    u = user()
    st.title(f"Welcome, {u['name']}")
    subjects = repo.teacher_subjects(u["id"])
    if not subjects:
        st.info("Create your first subject under **Subjects**.")
        return
    rows = []
    for s in subjects:
        students, sessions, present = repo.attendance_matrix(s["id"])
        possible = len(students) * len([x for x in sessions if not x["is_open"]])
        closed_ids = {x["id"] for x in sessions if not x["is_open"]}
        got = sum(1 for (sid, _) in present if sid in closed_ids)
        open_s = repo.open_session_for(s["id"])
        rows.append({"Subject": f"{s['code']} — {s['name']}", "Students": len(students),
                     "Faces enrolled": sum(1 for st_ in students
                                           if repo.count_face_embeddings(st_["id"]) >= settings.enrollment_min_photos),
                     "Sessions": len(sessions), "Avg attendance": pct(got, possible),
                     "Live": f"🟢 {len(repo.session_attendance(open_s['id']))} present" if open_s else ""})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    if service.get_spoof_model(settings) is None:
        st.warning("No anti-spoofing model is trained yet, so photo attacks won't be caught. See **System**.", icon="🛡️")


def teacher_subjects():
    u = user()
    st.title("📚 Subjects")
    with st.form("new_subject", clear_on_submit=True):
        c1, c2, c3 = st.columns([1, 3, 1])
        code = c1.text_input("Code", placeholder="CS 4375")
        name = c2.text_input("Name", placeholder="Introduction to Machine Learning")
        c3.write("")
        if c3.form_submit_button("Create", type="primary", width="stretch") and code and name:
            repo.create_subject(u["id"], code, name)
            st.rerun()

    for s in repo.teacher_subjects(u["id"]):
        with st.expander(f"**{s['code']}** — {s['name']}", expanded=False):
            c1, c2 = st.columns([1, 2])
            url = join_url(settings.app_base_url, s["join_code"])
            png = qr_png(url)
            with c1:
                st.image(png, caption=f"Join code: {s['join_code']}", width=220)
                st.download_button("Download QR", png, f"{s['code']}_join_qr.png", "image/png", key=f"dl{s['id']}")
                st.caption(url)
            with c2:
                students = repo.subject_students(s["id"])
                st.markdown(f"**Roster ({len(students)})**")
                if students:
                    df = pd.DataFrame([{"Name": x["name"], "Student ID": x.get("student_id") or "", "Email": x["email"],
                                        "Face photos": repo.count_face_embeddings(x["id"])} for x in students])
                    st.dataframe(df, hide_index=True, width="stretch")
                    rm = st.selectbox("Remove a student", ["—"] + [x["name"] for x in students], key=f"rm{s['id']}")
                    if rm != "—" and st.button("Remove", key=f"rmb{s['id']}"):
                        repo.unenroll(s["id"], next(x["id"] for x in students if x["name"] == rm))
                        st.rerun()
                else:
                    st.caption("Students join by scanning the QR or entering the join code.")
            if st.checkbox("Delete this subject and all its records", key=f"del{s['id']}"):
                if st.button("Confirm delete", type="primary", key=f"delb{s['id']}"):
                    repo.delete_subject(s["id"])
                    st.rerun()


def _pick_subject(label="Subject"):
    subjects = repo.teacher_subjects(user()["id"])
    if not subjects:
        st.info("Create a subject first.")
        return None
    by = {f"{s['code']} — {s['name']}": s for s in subjects}
    return by[st.selectbox(label, list(by))]


def teacher_take_attendance():
    st.title("🎥 Take attendance")
    subj = _pick_subject()
    if not subj:
        return
    sess = repo.open_session_for(subj["id"])
    if not sess:
        title = st.text_input("Session title (optional)", placeholder="Week 5 lecture")
        if st.button("▶ Open attendance", type="primary"):
            repo.open_session(subj["id"], title)
            st.rerun()
        return

    c1, c2 = st.columns([4, 1])
    c1.success(f"Attendance is **open** for {subj['code']} since {fmt_time(sess['opened_at'])}. "
               "Students can check in from their own devices, or use the classroom camera below.")
    if c2.button("⏹ Close session", type="primary", width="stretch"):
        repo.close_session(sess["id"])
        st.rerun()

    left, right = st.columns([3, 2])
    with left:
        st.subheader("Classroom camera")
        st.caption("One student at a time steps up to the camera.")
        k = f"kiosk_{sess['id']}"
        res = last_result(k)
        if res is not None:
            check_in_feedback(res)
        shot = st.camera_input("Kiosk", key=cam_key(k), label_visibility="collapsed")
        with st.spinner("Recognising…"):
            handle_capture(k, shot.getvalue() if shot else None,
                           lambda b: service.kiosk_check_in(repo, settings, sess["id"], b))

    with right:
        roster = repo.subject_students(subj["id"])
        marked = {a["student_id"]: a for a in repo.session_attendance(sess["id"])}
        st.subheader(f"Present {len(marked)}/{len(roster)}")
        st.dataframe(pd.DataFrame([{
            "Student": x["name"], "Status": "✅" if x["id"] in marked else "—",
            "Time": fmt_time(marked[x["id"]]["marked_at"])[-5:] if x["id"] in marked else "",
            "Via": marked[x["id"]]["method"] if x["id"] in marked else ""} for x in roster]),
            hide_index=True, width="stretch", height=min(400, 38 + 35 * max(1, len(roster))))
        with st.form("manual"):
            st.caption("Manual override")
            who = st.selectbox("Student", [x["name"] for x in roster] or ["—"])
            a, b = st.columns(2)
            mark = a.form_submit_button("Mark present")
            unmark = b.form_submit_button("Mark absent")
            if roster and (mark or unmark):
                sid = next(x["id"] for x in roster if x["name"] == who)
                if mark:
                    repo.mark_attendance(sess["id"], sid, "manual")
                else:
                    repo.unmark_attendance(sess["id"], sid)
                st.rerun()

    attempts = repo.session_attempts(sess["id"])
    flagged = [x for x in attempts if x["result"] in ("spoof", "no_match", "unknown")]
    with st.expander(f"Check-in log ({len(attempts)} attempts, {len(flagged)} flagged)", expanded=bool(flagged)):
        names = {x["id"]: x["name"] for x in roster}
        if attempts:
            st.dataframe(pd.DataFrame([{
                "Time": fmt_time(x["at"]), "Result": {"spoof": "🛡️ spoof", "no_match": "❌ wrong face",
                                                      "unknown": "❓ unknown face", "rejected": "⚠️ bad photo",
                                                      "present": "✅ present"}.get(x["result"], x["result"]),
                "Account": names.get(x["student_id"], ""), "Detail": x["detail"],
                "Distance": None if x["match_distance"] is None else round(x["match_distance"], 3),
                "Liveness": None if x["live_score"] is None else round(x["live_score"], 3)} for x in attempts]),
                hide_index=True, width="stretch")


def teacher_records():
    st.title("📊 Records")
    subj = _pick_subject()
    if not subj:
        return
    students, sessions, present = repo.attendance_matrix(subj["id"])
    if not sessions or not students:
        st.info("No sessions or students yet.")
        return
    cols = [x["title"] or fmt_time(x["opened_at"]) for x in sessions]
    closed = [x for x in sessions if not x["is_open"]]
    data = []
    for stu in students:
        row = {"Student": stu["name"], "Student ID": stu.get("student_id") or ""}
        for sess, col in zip(sessions, cols):
            here = (sess["id"], stu["id"]) in present
            row[col] = "✓" if here else ("…" if sess["is_open"] else "✗")
        n = sum((x["id"], stu["id"]) in present for x in closed)
        row["Attended"] = n
        row["%"] = round(100 * n / len(closed)) if closed else None
        data.append(row)
    df = pd.DataFrame(data)
    c1, c2, c3 = st.columns(3)
    c1.metric("Students", len(students))
    c2.metric("Sessions held", len(closed))
    c3.metric("Average attendance", f"{df['%'].mean():.0f}%" if closed else "–")
    if len(closed) < len(sessions):
        st.caption("… = session still open (not counted in percentages yet)")
    st.dataframe(df, hide_index=True, width="stretch")
    st.download_button("⬇ Download CSV", df.to_csv(index=False).encode(), f"{subj['code']}_attendance.csv", "text/csv")

    st.subheader("Attendance per session")
    per = pd.DataFrame({"Session": cols, "Present": [sum((s["id"], x["id"]) in present for x in students)
                                                     for s in sessions]}).set_index("Session")
    st.bar_chart(per, sort=False)
    low = df[df["%"].notna() & (df["%"] < 75)]
    if len(low):
        st.subheader("Below 75%")
        st.dataframe(low[["Student", "Student ID", "Attended", "%"]], hide_index=True)


def teacher_system():
    st.title("⚙️ System")
    c1, c2, c3 = st.columns(3)
    c1.metric("Database", "Supabase" if settings.use_supabase else "SQLite (local)")
    c2.metric("Face match threshold", settings.face_match_threshold)
    c3.metric("Enrolment photos required", settings.enrollment_min_photos)

    st.subheader("Anti-spoofing model (Support Vector Machine)")
    try:
        model = service.get_spoof_model(settings)
    except RuntimeError as e:
        st.error(str(e))
        return
    if model is None:
        st.warning(f"No model at `{settings.spoof_model_path}`. Train one:")
        st.code("python scripts/train_antispoof.py --celeba /path/to/CelebA_Spoof --replay /path/to/replayattack",
                language="bash")
        st.caption("Until then check-ins skip the liveness check"
                   + (" — and are blocked, because REQUIRE_ANTISPOOF is on." if settings.require_antispoof else "."))
        return
    thr = settings.spoof_threshold if settings.spoof_threshold >= 0 else model.threshold
    st.write(f"Classifier: **{model.metrics.get('classifier', 'svm').upper()}** on colour-LBP texture features · "
             f"trained on {', '.join(model.trained_on) or '—'} · {fmt_time(model.created_at)} · "
             f"live threshold **{thr:.3f}**")
    rows = []
    if "validation_metrics" in model.metrics:
        rows.append(("Validation", model.metrics["validation_metrics"]))
    rows += list(model.metrics.get("test", {}).items())
    if rows:
        st.dataframe(pd.DataFrame([{"Set": n, "Samples": m["n_live"] + m["n_spoof"],
                                    "Accuracy": f"{m['accuracy']:.1%}", "APCER": f"{m['APCER']:.1%}",
                                    "BPCER": f"{m['BPCER']:.1%}", "ACER": f"{m['ACER']:.1%}",
                                    "AUC": f"{m.get('AUC', float('nan')):.3f}"} for n, m in rows]),
                     hide_index=True, width="stretch")
        st.caption("APCER = attacks wrongly accepted · BPCER = real students wrongly rejected · ACER = their average")

    st.subheader("Try it")
    img = st.file_uploader("Upload a face photo (real, or a photo of a printed/screen photo)", type=["jpg", "jpeg", "png"])
    if img:
        a = service.analyze(img.getvalue(), settings)
        label = "" if a.live_score is None else f"live {a.live_score:.2f}"
        if a.rgb is not None:
            st.image(annotate(a.rgb, a.box, bool(a.is_live), label), width=420)
        st.write(a.message if not a.ok else f"Looks live (score {a.live_score:.2f} ≥ {thr:.2f}).")


# ============================================================================ navigation
u = user()
if not u:
    pg = st.navigation([st.Page(login_page, title="Log in", icon="🔑")])
else:
    if u["role"] == "student":
        default = student_join if st.session_state.get("pending_join") else student_home
        pages = [st.Page(student_home, title="Home", icon="🏠", default=default is student_home),
                 st.Page(student_check_in, title="Check in", icon="✅"),
                 st.Page(student_face, title="My face", icon="📸"),
                 st.Page(student_join, title="Join subject", icon="➕", default=default is student_join),
                 st.Page(student_history, title="My attendance", icon="📅")]
    else:
        pages = [st.Page(teacher_home, title="Home", icon="🏠", default=True),
                 st.Page(teacher_take_attendance, title="Take attendance", icon="🎥"),
                 st.Page(teacher_subjects, title="Subjects", icon="📚"),
                 st.Page(teacher_records, title="Records", icon="📊"),
                 st.Page(teacher_system, title="System", icon="⚙️")]
    pg = st.navigation(pages)
    with st.sidebar:
        st.markdown(f"**{u['name']}**  \n{u['role'].title()} · {u['email']}")
        if st.button("Log out"):
            logout()
pg.run()
