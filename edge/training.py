"""Training for both models (Tier 2).

quality model : tiny MLP on 13 image features computed by the phone.
                Trained here, exported to JSON, run in the phone browser.
field model   : TF-IDF character n-grams + numeric line features ->
                logistic regression. Trained and run on the edge server.
"""
import json
import threading

import joblib
import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

from . import db, registry
from .config import QUALITY_FEATURE_VERSION, QUALITY_LABELS, QUALITY_N_FEATURES, FIELD_LABELS
from .features import NUMERIC_FEATURE_NAMES, is_junk, line_numeric_features, rule_label

_train_lock = threading.Lock()


class TrainingError(Exception):
    pass


def _report(y_true, y_pred, labels):
    present = [l for l in labels if l in set(y_true) | set(y_pred)]
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=present, zero_division=0)
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, labels=present, average="macro", zero_division=0)), 4),
        "per_class": {
            lab: {"precision": round(float(p[i]), 4), "recall": round(float(r[i]), 4),
                  "f1": round(float(f[i]), 4), "support": int(s[i])}
            for i, lab in enumerate(present)
        },
        "confusion_matrix": {"labels": present,
                             "matrix": confusion_matrix(y_true, y_pred, labels=present).tolist()},
    }


# ---------------------------------------------------------------- quality model

def _make_mlp():
    return MLPClassifier(hidden_layer_sizes=(16,), activation="relu", alpha=1e-3,
                         max_iter=3000, random_state=0)


def train_quality(include_synthetic=False):
    with _train_lock:
        sql = "SELECT label, features FROM frames WHERE label IS NOT NULL AND feature_version=?"
        params = [QUALITY_FEATURE_VERSION]
        if not include_synthetic:
            sql += " AND source != 'synthetic'"
        rows = db.query(sql, params)
        rows = [r for r in rows if len(json.loads(r["features"])) == QUALITY_N_FEATURES]
        if len(rows) < 8:
            raise TrainingError(f"Need at least 8 labeled frames, have {len(rows)}.")
        X = np.array([json.loads(r["features"]) for r in rows], dtype=float)
        y = np.array([r["label"] for r in rows])
        classes, counts = np.unique(y, return_counts=True)
        if len(classes) < 2:
            raise TrainingError("Need labeled frames from at least 2 classes.")

        # Hold out 25% for evaluation when every class has enough examples.
        held_out = len(rows) >= 12 and counts.min() >= 2
        if held_out:
            Xtr, Xva, ytr, yva = train_test_split(X, y, test_size=0.25, stratify=y, random_state=0)
        else:
            Xtr, Xva, ytr, yva = X, X, y, y

        scaler = StandardScaler().fit(Xtr)
        clf = _make_mlp().fit(scaler.transform(Xtr), ytr)
        metrics = _report(list(yva), list(clf.predict(scaler.transform(Xva))), QUALITY_LABELS)
        metrics["evaluated_on"] = "holdout" if held_out else "training data (too few examples to hold out)"

        # Deploy a model refit on all data; the metrics above come from the holdout.
        scaler = StandardScaler().fit(X)
        clf = _make_mlp().fit(scaler.transform(X), y)

        version = registry.next_version("quality")
        export = {
            "kind": "quality",
            "version": version,
            "feature_version": QUALITY_FEATURE_VERSION,
            "classes": [str(c) for c in clf.classes_],
            "mean": scaler.mean_.tolist(),
            "scale": scaler.scale_.tolist(),
            "layers": [{"W": W.tolist(), "b": b.tolist()} for W, b in zip(clf.coefs_, clf.intercepts_)],
            "hidden_activation": "relu",
            "out_activation": clf.out_activation_,
        }
        n_params = int(sum(W.size + b.size for W, b in zip(clf.coefs_, clf.intercepts_)))
        out = registry.version_dir("quality", version)
        payload = json.dumps(export)
        (out / "model.json").write_text(payload, encoding="utf-8")
        joblib.dump({"scaler": scaler, "clf": clf}, out / "model.joblib")
        info = {
            "n_examples": len(rows), "n_train": len(ytr), "n_eval": len(yva),
            "class_counts": {str(c): int(n) for c, n in zip(classes, counts)},
            "include_synthetic": include_synthetic,
            "n_params": n_params, "size_bytes_json": len(payload.encode()),
            "architecture": f"{QUALITY_N_FEATURES} -> 16 (ReLU) -> {len(clf.classes_) if len(clf.classes_) > 2 else 1}",
        }
        promoted = registry.register("quality", version, metrics, info, primary_metric="macro_f1")
        return {"version": version, "promoted": promoted, "metrics": metrics, **info}


def quality_model_json(version=None):
    version = version or registry.current("quality")
    if not version:
        return None
    path = registry.version_dir("quality", version) / "model.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


# ------------------------------------------------------------------ field model

def _line_matrix(rows, vectorizer, scaler, fit=False):
    """rows: list of dicts with text, x0..y1, idx, n_lines, img_w, img_h."""
    texts = [r["text"].lower() for r in rows]
    num = np.array([line_numeric_features(r, r["idx"], r["n_lines"], r["img_w"], r["img_h"]) for r in rows])
    if fit:
        T = vectorizer.fit_transform(texts)
        N = scaler.fit_transform(num)
    else:
        T = vectorizer.transform(texts)
        N = scaler.transform(num)
    return hstack([T, csr_matrix(N)]).tocsr()


def _new_field_parts():
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=1, max_features=5000, sublinear_tf=True)
    clf = LogisticRegression(max_iter=3000, class_weight="balanced", C=2.0)
    return vec, StandardScaler(), clf


def _labeled_lines(include_synthetic):
    sql = """SELECT l.*, r.img_w, r.img_h, r.source,
                    (SELECT COUNT(*) FROM lines l2 WHERE l2.receipt_id = l.receipt_id) AS n_lines
             FROM lines l JOIN receipts r ON r.id = l.receipt_id
             WHERE l.label_field IS NOT NULL"""
    if not include_synthetic:
        sql += " AND r.source != 'synthetic'"
    # Skip OCR noise even if it was labeled: it teaches the model nothing useful.
    return [r for r in db.query(sql) if not is_junk(r["text"], r["conf"])]


def train_fields(include_synthetic=False):
    with _train_lock:
        rows = _labeled_lines(include_synthetic)
        receipts = {r["receipt_id"] for r in rows}
        if len(rows) < 20 or len(receipts) < 2:
            raise TrainingError(f"Need at least 20 labeled lines from 2+ receipts, have {len(rows)} lines from {len(receipts)} receipts.")
        y = np.array([r["label_field"] for r in rows])
        classes, counts = np.unique(y, return_counts=True)
        if len(classes) < 2:
            raise TrainingError("Need labeled lines from at least 2 field types.")

        # Split BY RECEIPT so lines from the same receipt never appear in both
        # train and evaluation (avoids leakage and inflated scores).
        groups = np.array([r["receipt_id"] for r in rows])
        held_out = len(receipts) >= 4
        if held_out:
            gss = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=0)
            tr_idx, va_idx = next(gss.split(np.zeros(len(rows)), y, groups))
            if len(set(y[tr_idx])) < 2:
                held_out = False
        if not held_out:
            tr_idx = va_idx = np.arange(len(rows))

        vec, scaler, clf = _new_field_parts()
        Xtr = _line_matrix([rows[i] for i in tr_idx], vec, scaler, fit=True)
        clf.fit(Xtr, y[tr_idx])
        Xva = _line_matrix([rows[i] for i in va_idx], vec, scaler)
        metrics = _report(list(y[va_idx]), list(clf.predict(Xva)), FIELD_LABELS)
        metrics["evaluated_on"] = "held-out receipts" if held_out else "training data (too few receipts to hold out)"
        metrics["total_recall"] = metrics["per_class"].get("total", {}).get("recall", 0.0)

        # Refit on everything for deployment.
        vec, scaler, clf = _new_field_parts()
        clf.fit(_line_matrix(rows, vec, scaler, fit=True), y)

        version = registry.next_version("fields")
        out = registry.version_dir("fields", version)
        joblib.dump({"vectorizer": vec, "scaler": scaler, "clf": clf,
                     "numeric_features": NUMERIC_FEATURE_NAMES}, out / "model.joblib")
        info = {
            "n_examples": len(rows), "n_receipts": len(receipts),
            "n_train": int(len(tr_idx)), "n_eval": int(len(va_idx)),
            "class_counts": {str(c): int(n) for c, n in zip(classes, counts)},
            "include_synthetic": include_synthetic,
            "n_features": int(len(vec.vocabulary_) + len(NUMERIC_FEATURE_NAMES)),
            "architecture": "char 2-4gram TF-IDF + 22 numeric features -> logistic regression",
        }
        promoted = registry.register("fields", version, metrics, info, primary_metric="macro_f1")
        _field_cache.clear()
        return {"version": version, "promoted": promoted, "metrics": metrics, **info}


_field_cache = {}


def _load_field_model():
    version = registry.current("fields")
    if not version:
        return None, None
    if version not in _field_cache:
        path = registry.version_dir("fields", version) / "model.joblib"
        if not path.exists():
            return None, None
        _field_cache.clear()
        _field_cache[version] = joblib.load(path)
    return version, _field_cache[version]


def predict_fields(lines, img_w, img_h):
    """Returns (model_version or 'rules', [(field, confidence), ...])."""
    n = len(lines)
    if n == 0:
        return "rules", []
    version, model = _load_field_model()
    if model is None:
        return "rules", [rule_label(l, i, n) for i, l in enumerate(lines)]
    rows = [{**l, "idx": i, "n_lines": n, "img_w": img_w, "img_h": img_h} for i, l in enumerate(lines)]
    X = _line_matrix(rows, model["vectorizer"], model["scaler"])
    proba = model["clf"].predict_proba(X)
    classes = model["clf"].classes_
    out = []
    for p in proba:
        k = int(np.argmax(p))
        out.append((str(classes[k]), float(p[k])))
    return version, out
