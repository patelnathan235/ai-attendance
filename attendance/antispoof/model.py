"""Anti-spoofing classifier: build, score, save, load."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .features import FEATURE_VERSION, colour_lbp

LIVE, SPOOF = 1, 0


def build_classifier(kind: str = "svm", seed: int = 0) -> Pipeline:
    if kind == "svm":
        # RBF-kernel SVM; Platt scaling (sigmoid calibration) turns its margin into P(live).
        svm = SVC(kernel="rbf", C=10.0, gamma="scale", class_weight="balanced", random_state=seed)
        clf = CalibratedClassifierCV(svm, method="sigmoid", cv=5, ensemble=False)
    elif kind == "rf":
        clf = RandomForestClassifier(n_estimators=400, min_samples_leaf=2, class_weight="balanced",
                                     n_jobs=-1, random_state=seed)
    elif kind == "logreg":
        clf = LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced")
    else:
        raise ValueError(f"unknown classifier '{kind}' (use svm, rf or logreg)")
    return Pipeline([("scale", StandardScaler()), ("clf", clf)])


# ---------------------------------------------------------------- metrics (ISO/IEC 30107-3)
def pad_metrics(y_true: np.ndarray, live_prob: np.ndarray, threshold: float) -> dict:
    """APCER: attacks accepted as live. BPCER: genuine users rejected. ACER: their mean."""
    y_true = np.asarray(y_true)
    pred_live = np.asarray(live_prob) >= threshold
    spoof, live = y_true == SPOOF, y_true == LIVE
    apcer = float(pred_live[spoof].mean()) if spoof.any() else float("nan")
    bpcer = float((~pred_live[live]).mean()) if live.any() else float("nan")
    out = {
        "threshold": float(threshold),
        "n_live": int(live.sum()), "n_spoof": int(spoof.sum()),
        "accuracy": float((pred_live == live).mean()),
        "APCER": apcer, "BPCER": bpcer, "ACER": (apcer + bpcer) / 2,
    }
    if live.any() and spoof.any():
        out["AUC"] = float(roc_auc_score(y_true, live_prob))
        out["EER"], _ = equal_error_rate(y_true, live_prob)
    return out


def equal_error_rate(y_true: np.ndarray, live_prob: np.ndarray) -> tuple[float, float]:
    """Returns (EER, threshold at EER)."""
    fpr, tpr, thr = roc_curve(y_true, live_prob, pos_label=LIVE)
    fnr = 1 - tpr
    i = int(np.nanargmin(np.abs(fnr - fpr)))
    t = float(np.clip(thr[i], 0.0, 1.0))
    return float((fpr[i] + fnr[i]) / 2), t


# ---------------------------------------------------------------- persisted model
@dataclass
class SpoofModel:
    pipeline: Pipeline
    threshold: float = 0.5
    feature_version: str = FEATURE_VERSION
    trained_on: list[str] = field(default_factory=list)
    metrics: dict = field(default_factory=dict)
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds"))

    def live_probability(self, face_rgb: np.ndarray) -> float:
        feat = colour_lbp(face_rgb)[None, :]
        classes = list(self.pipeline.classes_)
        return float(self.pipeline.predict_proba(feat)[0, classes.index(LIVE)])

    def live_probability_batch(self, feats: np.ndarray) -> np.ndarray:
        classes = list(self.pipeline.classes_)
        return self.pipeline.predict_proba(feats)[:, classes.index(LIVE)]

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.__dict__, path)

    @classmethod
    def load(cls, path: str | Path) -> "SpoofModel | None":
        path = Path(path)
        if not path.exists():
            return None
        data = joblib.load(path)
        if data.get("feature_version") != FEATURE_VERSION:
            raise RuntimeError(
                f"{path} was trained with features '{data.get('feature_version')}', "
                f"this code uses '{FEATURE_VERSION}'. Retrain with scripts/train_antispoof.py."
            )
        return cls(**data)
