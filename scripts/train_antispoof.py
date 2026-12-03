"""Train the anti-spoofing model.

Examples
--------
CelebA-Spoof only (sampled, so it finishes in minutes rather than hours)::

    python scripts/train_antispoof.py --celeba /data/CelebA_Spoof --max-per-class 8000

Both datasets from the proposal::

    python scripts/train_antispoof.py --celeba /data/CelebA_Spoof --replay /data/replayattack

Add photos captured in your own classroom (recommended — cross-dataset
generalisation of texture features is limited)::

    python scripts/train_antispoof.py --celeba /data/CelebA_Spoof --folder data/my_spoof_photos

The decision threshold is chosen at the Equal Error Rate on a validation set
(Replay-Attack ``devel`` if given, otherwise 15% of the training data), then
APCER / BPCER / ACER / AUC are reported on each test set.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from attendance.antispoof import datasets as ds  # noqa: E402
from attendance.antispoof.features import FEATURE_VERSION  # noqa: E402
from attendance.antispoof.model import SpoofModel, build_classifier, equal_error_rate, pad_metrics  # noqa: E402
from attendance.config import ROOT  # noqa: E402


def features_cached(items: list[ds.Item], frame_step: int, cache_dir: Path, n_jobs: int) -> tuple[np.ndarray, np.ndarray]:
    if not items:
        return np.empty((0, 0), np.float32), np.empty((0,), np.int64)
    key = hashlib.sha1(
        (FEATURE_VERSION + str(frame_step) + "".join(f"{i.path}|{i.label}" for i in items)).encode()
    ).hexdigest()[:16]
    cache = cache_dir / f"{key}.npz"
    if cache.exists():
        d = np.load(cache)
        print(f"  loaded {len(d['y'])} cached feature rows ({cache.name})")
        return d["X"], d["y"]
    t = time.time()
    X, y = ds.extract_all(items, frame_step=frame_step, n_jobs=n_jobs)
    print(f"  extracted {len(y)} feature rows from {len(items)} items in {time.time() - t:.0f}s")
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, X=X, y=y)
    return X, y


def stack(parts: list[tuple[np.ndarray, np.ndarray]]) -> tuple[np.ndarray, np.ndarray]:
    parts = [p for p in parts if len(p[1])]
    if not parts:
        return np.empty((0, 0), np.float32), np.empty((0,), np.int64)
    return np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--celeba", help="CelebA-Spoof root (folder containing Data/)")
    ap.add_argument("--replay", help="Replay-Attack root (folder containing train/ devel/ test/)")
    ap.add_argument("--folder", help="your own live/ spoof/ photos (optionally under train/ and test/)")
    ap.add_argument("--max-per-class", type=int, default=8000,
                    help="cap on images per class per image dataset split (default 8000; 0 = no cap)")
    ap.add_argument("--frame-step", type=int, default=10, help="use every Nth video frame (Replay-Attack)")
    ap.add_argument("--classifier", choices=["svm", "rf", "logreg"], default="svm")
    ap.add_argument("--out", default=str(ROOT / "models" / "antispoof.joblib"))
    ap.add_argument("--report", default=None, help="where to write the JSON metrics report (default: next to --out)")
    ap.add_argument("--cache-dir", default=str(ROOT / "data" / "feature_cache"))
    ap.add_argument("--jobs", type=int, default=-1)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    if not (args.celeba or args.replay or args.folder):
        ap.error("give at least one of --celeba, --replay, --folder")
    cap = args.max_per_class or None
    cache_dir = Path(args.cache_dir)

    train_parts, val_parts, tests = [], [], {}

    if args.celeba:
        print("CelebA-Spoof")
        train_parts.append(features_cached(ds.list_celeba(args.celeba, "train", cap, args.seed), 1, cache_dir, args.jobs))
        tests["CelebA-Spoof test"] = features_cached(
            ds.list_celeba(args.celeba, "test", cap // 2 if cap else None, args.seed), 1, cache_dir, args.jobs)

    if args.replay:
        print("Replay-Attack")
        train_parts.append(features_cached(ds.list_replay(args.replay, "train"), args.frame_step, cache_dir, args.jobs))
        if (Path(args.replay) / "devel").exists():
            val_parts.append(features_cached(ds.list_replay(args.replay, "devel"), args.frame_step, cache_dir, args.jobs))
        if (Path(args.replay) / "test").exists():
            tests["Replay-Attack test"] = features_cached(
                ds.list_replay(args.replay, "test"), args.frame_step, cache_dir, args.jobs)

    if args.folder:
        print("Own photos")
        has_splits = (Path(args.folder) / "train").is_dir()
        tr = features_cached(ds.list_folder(args.folder, "train" if has_splits else None, cap, args.seed),
                             1, cache_dir, args.jobs)
        if has_splits and (Path(args.folder) / "test").is_dir():
            tests["Own photos test"] = features_cached(ds.list_folder(args.folder, "test", cap, args.seed),
                                                       1, cache_dir, args.jobs)
            train_parts.append(tr)
        elif len(tr[1]) >= 10:
            Xa, Xb, ya, yb = train_test_split(*tr, test_size=0.25, stratify=tr[1], random_state=args.seed)
            train_parts.append((Xa, ya))
            tests["Own photos (held-out 25%)"] = (Xb, yb)
        else:
            train_parts.append(tr)

    X, y = stack(train_parts)
    if len(np.unique(y)) < 2:
        print("ERROR: training data needs both live and spoof examples.", file=sys.stderr)
        return 1

    Xv, yv = stack(val_parts)
    if len(np.unique(yv)) < 2:
        X, Xv, y, yv = train_test_split(X, y, test_size=0.15, stratify=y, random_state=args.seed)
        val_name = "15% of training data"
    else:
        val_name = "Replay-Attack devel"

    print(f"\nTraining {args.classifier.upper()} on {len(y)} samples "
          f"({int((y == 1).sum())} live / {int((y == 0).sum())} spoof)...")
    t = time.time()
    pipe = build_classifier(args.classifier, args.seed).fit(X, y)
    print(f"  done in {time.time() - t:.0f}s")

    model = SpoofModel(pipeline=pipe, trained_on=[s for s, v in
                       (("CelebA-Spoof", args.celeba), ("Replay-Attack", args.replay), ("own photos", args.folder)) if v])
    val_prob = model.live_probability_batch(Xv)
    eer, thr = equal_error_rate(yv, val_prob)
    model.threshold = thr
    print(f"\nThreshold chosen on {val_name}: {thr:.3f} (validation EER {eer:.2%})")

    report = {"classifier": args.classifier, "threshold": thr, "validation": val_name,
              "validation_metrics": pad_metrics(yv, val_prob, thr), "test": {}}
    for name, (Xt, yt) in tests.items():
        if len(yt) == 0:
            continue
        report["test"][name] = pad_metrics(yt, model.live_probability_batch(Xt), thr)

    print("\n{:<28} {:>7} {:>7} {:>7} {:>7} {:>7} {:>7}".format("Set", "N", "Acc", "APCER", "BPCER", "ACER", "AUC"))
    rows = [("validation", report["validation_metrics"])] + list(report["test"].items())
    for name, m in rows:
        print("{:<28} {:>7} {:>6.1%} {:>6.1%} {:>6.1%} {:>6.1%} {:>7.3f}".format(
            name[:28], m["n_live"] + m["n_spoof"], m["accuracy"], m["APCER"], m["BPCER"], m["ACER"], m.get("AUC", float("nan"))))

    model.metrics = report
    model.save(args.out)
    report_path = Path(args.report) if args.report else Path(args.out).with_suffix(".report.json")
    report_path.write_text(json.dumps(report, indent=2))
    print(f"\nSaved model → {args.out}\nSaved report → {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
