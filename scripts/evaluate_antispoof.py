"""Evaluate a trained anti-spoofing model on a dataset split (e.g. cross-dataset).

    # trained on CelebA-Spoof, tested on Replay-Attack:
    python scripts/evaluate_antispoof.py --replay /data/replayattack --split test
    python scripts/evaluate_antispoof.py --folder data/classroom_test
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from attendance.antispoof import datasets as ds  # noqa: E402
from attendance.antispoof.model import SpoofModel, pad_metrics  # noqa: E402
from attendance.config import ROOT  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=str(ROOT / "models" / "antispoof.joblib"))
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--celeba")
    g.add_argument("--replay")
    g.add_argument("--folder")
    ap.add_argument("--split", default="test")
    ap.add_argument("--max-per-class", type=int, default=4000)
    ap.add_argument("--frame-step", type=int, default=10)
    ap.add_argument("--threshold", type=float, help="override the model's threshold")
    ap.add_argument("--out")
    args = ap.parse_args(argv)

    model = SpoofModel.load(args.model)
    if model is None:
        print(f"No model at {args.model}. Train one with scripts/train_antispoof.py", file=sys.stderr)
        return 1
    if args.celeba:
        items = ds.list_celeba(args.celeba, args.split, args.max_per_class or None)
    elif args.replay:
        items = ds.list_replay(args.replay, args.split)
    else:
        items = ds.list_folder(args.folder, args.split if (Path(args.folder) / args.split).is_dir() else None,
                               args.max_per_class or None)
    X, y = ds.extract_all(items, frame_step=args.frame_step)
    if len(y) == 0:
        print("No usable faces found.", file=sys.stderr)
        return 1
    m = pad_metrics(y, model.live_probability_batch(X), args.threshold if args.threshold is not None else model.threshold)
    for k, v in m.items():
        print(f"{k:>10}: {v:.4f}" if isinstance(v, float) else f"{k:>10}: {v}")
    if args.out:
        Path(args.out).write_text(json.dumps(m, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
