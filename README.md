# AI-Assisted Attendance System

Nathan Patel & Haripriya Kotapati — Team 7

A Streamlit web app where students check in to class by face. It recognises enrolled students and
uses a **Support Vector Machine** to reject printed photos and screen replays (spoofing).
Voice recognition is out of scope for this version.

## Features

| Proposal feature | Where it lives |
|---|---|
| Student enrolment | **My face** page: 3+ webcam photos → 128-d face embeddings (photos are not stored) |
| Face recognition | `attendance/face.py`: dlib detector + ResNet embeddings, Euclidean-distance matching |
| Anti-spoofing detection | `attendance/antispoof/`: colour-LBP texture features + **SVM** (scikit-learn) |
| QR-based subject enrolment | Teacher **Subjects** page shows a QR code / join code; students scan it to join |
| Teacher & student dashboards | Role-based pages in `app.py` |
| Attendance record management | Open/close sessions, classroom kiosk camera, manual override, records grid, CSV export, check-in log with spoof flags |
| Supabase | `attendance/db.py`: uses Supabase when configured, otherwise a local SQLite file |
| Measurable results | `scripts/train_antispoof.py` / `evaluate_antispoof.py` (APCER, BPCER, ACER, AUC, EER), `scripts/evaluate_face_recognition.py` (TAR/FAR, rank-1) |

### Two ways to check in
* **Student device**: the student logs in and takes a selfie. The face must match *that account's* enrolled
  face (1:1 verification), which stops students checking in their friends.
* **Classroom kiosk**: the teacher's laptop camera identifies whoever steps up, among students enrolled in
  the subject (1:N identification).

Both run the same pipeline: **detect exactly one face → anti-spoofing SVM → embedding → match → record.**
Every attempt, including rejected and spoofed ones, is logged for the teacher.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Open http://localhost:8501, create a teacher account and a student account, then:

1. **Teacher → Subjects**: create a subject; it shows a QR code and join code.
2. **Student → Join subject**: enter the code (or scan the QR).
3. **Student → My face**: take 3 photos.
4. **Teacher → Take attendance → Open attendance**; then the student uses **Check in**, or the teacher uses the classroom camera.
5. **Teacher → Records**: grid, percentages, CSV download.

Run the tests with `pytest -q`.

> Webcams in the browser need HTTPS or `localhost`. To let phones on the same Wi-Fi use it, deploy it
> (e.g. Streamlit Community Cloud) or put it behind an HTTPS tunnel, and set `APP_BASE_URL` so the QR codes
> point to that address.

## The ML model: SVM anti-spoofing

**Why texture?** A photo of a photo, or of a phone screen, loses fine skin detail and picks up print dots,
screen moiré and a different colour range. Local Binary Patterns (LBP) capture that micro-texture.

**Features** (`attendance/antispoof/features.py`): the face crop is resized to 64×64 and converted to the
HSV and YCbCr colour spaces. For each of the 6 channels, at radius 1 and 2, we take a 59-bin uniform-LBP histogram →
**708 features**. This follows Boulkenafet et al., *Face Spoofing Detection Using Colour Texture Analysis* (IEEE TIFS 2016).

**Classifier** (`attendance/antispoof/model.py`): `StandardScaler → SVC(kernel="rbf", C=10, class_weight="balanced")`.
Platt scaling (sigmoid calibration) turns the SVM margin into P(live). The accept threshold is set at the
equal-error-rate point on validation data.

For your results slide, the same script can train baselines from other course topics:
`--classifier logreg` (Logistic Regression) and `--classifier rf` (Random Forest, ensemble learning).

### Training

Download the datasets (both need a licence/registration):
* CelebA-Spoof: https://github.com/ZhangYuanhan-AI/CelebA-Spoof
* Replay-Attack: https://www.idiap.ch/en/dataset/replayattack

```bash
# CelebA-Spoof only, 8,000 images per class (minutes, not hours)
python scripts/train_antispoof.py --celeba /data/CelebA_Spoof

# Both datasets from the proposal
python scripts/train_antispoof.py --celeba /data/CelebA_Spoof --replay /data/replayattack

# Compare with the baselines
python scripts/train_antispoof.py --celeba /data/CelebA_Spoof --classifier logreg --out models/logreg.joblib
python scripts/train_antispoof.py --celeba /data/CelebA_Spoof --classifier rf --out models/rf.joblib

# Cross-dataset test: train on CelebA-Spoof, evaluate on Replay-Attack
python scripts/evaluate_antispoof.py --replay /data/replayattack --split test
```

The model is saved to `models/antispoof.joblib` and the app picks it up immediately; the **System** page shows its metrics
and lets you test a photo. Extracted features are cached in `data/feature_cache/`, so re-runs are fast.

**Strong tip:** texture models trained on one dataset often do worse on a new camera. Collect ~100 live photos and
~100 photos of printed/phone-screen faces from your own webcam, and add them:

```
my_photos/live/*.jpg
my_photos/spoof/*.jpg
```
```bash
python scripts/train_antispoof.py --celeba /data/CelebA_Spoof --folder my_photos
```

### Metrics (ISO/IEC 30107-3)
* **APCER**: share of attacks wrongly accepted as live
* **BPCER**: share of real students wrongly rejected
* **ACER**: their average; also **AUC** and **EER**

Face recognition: put 2+ photos per person in `faces/<name>/` and run
`python scripts/evaluate_face_recognition.py faces/` for TAR/FAR at several thresholds, EER and rank-1 identification accuracy.

## Supabase

1. Create a project and run `supabase_schema.sql` in the SQL editor.
2. Copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml` and fill in `SUPABASE_URL` and the **service-role** key
   (Settings → API). Row Level Security is on with no public policies, so only the server can read the data.

Without those two settings the app uses `data/attendance.db` (SQLite) and needs no setup.

## Settings

Set these as environment variables or in `.streamlit/secrets.toml`:

| Name | Default | Meaning |
|---|---|---|
| `FACE_MATCH_THRESHOLD` | 0.5 | Max embedding distance to count as the same person (dlib suggests 0.6; lower is stricter) |
| `ENROLLMENT_MIN_PHOTOS` | 3 | Photos needed for a complete enrolment |
| `REQUIRE_ANTISPOOF` | false | If true, check-ins are blocked until a model is trained |
| `SPOOF_THRESHOLD` | learned | Override the P(live) threshold |
| `APP_BASE_URL` | http://localhost:8501 | Used in QR codes |
| `TEACHER_SIGNUP_CODE` | none | Required to register as a teacher |
| `SQLITE_PATH` | data/attendance.db | Local database file |

## Project layout

```
app.py                         Streamlit UI (login, student pages, teacher pages)
attendance/
  config.py                    settings
  db.py                        SQLite / Supabase backends + Repository (all data logic)
  face.py                      dlib detection, embeddings, matching
  service.py                   enrolment, self check-in, kiosk check-in pipelines
  ui_helpers.py                QR codes, image annotation, formatting
  antispoof/
    features.py                colour-LBP features
    model.py                   SVM / baselines, PAD metrics, save/load
    datasets.py                CelebA-Spoof, Replay-Attack and own-photo loaders
scripts/
  train_antispoof.py           train + evaluate + save
  evaluate_antispoof.py        evaluate a saved model on any dataset split
  evaluate_face_recognition.py TAR/FAR/EER/rank-1 on your own face photos
supabase_schema.sql            tables for Supabase
tests/test_system.py           end-to-end tests (uses a sample face image from scikit-image)
```

## Known limitations
* A single-frame texture model can be beaten by high-quality video replays or masks. Adding
  a blink/head-turn challenge, or a depth/IR camera, would be the next step.
* HOG face detection works best with frontal faces in decent light.
* Passwords are hashed with PBKDF2, but there is no password reset or email verification.
