"""Measure face-recognition accuracy on your own photos.

Folder layout (one sub-folder per person, 2+ photos each)::

    faces/alice/1.jpg  faces/alice/2.jpg  faces/bob/1.jpg ...

Reports
* verification: true-accept rate (TAR) and false-accept rate (FAR) at several
  distance thresholds, plus the equal error rate;
* identification: leave-one-out rank-1 accuracy, which is what the classroom
  kiosk does (match one photo against everyone enrolled).

    python scripts/evaluate_face_recognition.py faces/ --out face_report.json
"""
from __future__ import annotations

import argparse
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from attendance.face import get_engine, load_rgb  # noqa: E402

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder")
    ap.add_argument("--thresholds", default="0.4,0.45,0.5,0.55,0.6")
    ap.add_argument("--out", help="write JSON report here")
    args = ap.parse_args(argv)

    engine = get_engine()
    embs, labels, skipped = [], [], 0
    for person in sorted(p for p in Path(args.folder).iterdir() if p.is_dir()):
        for img in sorted(person.iterdir()):
            if img.suffix.lower() not in IMG_EXT:
                continue
            rgb = load_rgb(img.read_bytes())
            boxes = engine.detect(rgb)
            if not boxes:
                skipped += 1
                continue
            embs.append(engine.encode(rgb, boxes[0]))
            labels.append(person.name)
    if len(set(labels)) < 2:
        print("Need at least two people with detectable faces.", file=sys.stderr)
        return 1
    E, L = np.stack(embs), np.asarray(labels)
    print(f"{len(L)} faces from {len(set(L))} people ({skipped} images skipped: no face found)")

    gen, imp = [], []
    for i, j in combinations(range(len(L)), 2):
        (gen if L[i] == L[j] else imp).append(float(np.linalg.norm(E[i] - E[j])))
    gen, imp = np.asarray(gen), np.asarray(imp)

    report = {"n_faces": int(len(L)), "n_people": int(len(set(L))), "skipped": skipped,
              "genuine_pairs": int(len(gen)), "impostor_pairs": int(len(imp)), "verification": {}}
    print(f"\n{'threshold':>9} {'TAR':>8} {'FAR':>8}")
    for t in (float(x) for x in args.thresholds.split(",")):
        tar = float((gen <= t).mean()) if len(gen) else float("nan")
        far = float((imp <= t).mean()) if len(imp) else float("nan")
        report["verification"][f"{t:.2f}"] = {"TAR": tar, "FAR": far}
        print(f"{t:>9.2f} {tar:>8.2%} {far:>8.4%}")

    if len(gen) and len(imp):
        ts = np.linspace(0.2, 0.9, 141)
        frr = np.array([(gen > t).mean() for t in ts])
        far = np.array([(imp <= t).mean() for t in ts])
        k = int(np.argmin(np.abs(frr - far)))
        report["EER"], report["EER_threshold"] = float((frr[k] + far[k]) / 2), float(ts[k])
        print(f"\nEER {report['EER']:.2%} at distance {ts[k]:.2f}")

    # leave-one-out rank-1 identification (only probes whose identity has another photo)
    D = np.linalg.norm(E[:, None, :] - E[None, :, :], axis=2)
    np.fill_diagonal(D, np.inf)
    probes = [i for i in range(len(L)) if (L == L[i]).sum() > 1]
    if probes:
        acc = float(np.mean([L[int(np.argmin(D[i]))] == L[i] for i in probes]))
        report["rank1_identification"] = acc
        print(f"Rank-1 identification (leave-one-out, {len(probes)} probes): {acc:.2%}")

    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=2))
        print(f"Saved → {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
