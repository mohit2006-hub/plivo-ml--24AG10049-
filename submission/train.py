"""Trains the end-of-turn model on the two provided language folders and
saves a SAVED model (model.pkl) for predict.py to load. Not run at predict
time -- predict.py never refits.

Usage:
    python train.py --data_dirs ../eot_handout/eot_data/english ../eot_handout/eot_data/hindi \
        --out model.pkl
"""
import argparse
import csv
import os
import pickle
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from audio_utils import load_wav
from features import extract_features, N_FEATURES

STARTER_DIR = os.path.join(os.path.dirname(__file__), "..", "eot_handout", "starter")
sys.path.insert(0, STARTER_DIR)
import score as scorer  # noqa: E402  (provided official scorer)


def load_dataset(data_dirs):
    X, y, groups, meta = [], [], [], []
    cache = {}
    for data_dir in data_dirs:
        lang = os.path.basename(os.path.normpath(data_dir))
        with open(os.path.join(data_dir, "labels.csv")) as f:
            rows = list(csv.DictReader(f))
        by_turn_ends = {}  # turn_id -> list of pause_end seen so far, in order
        by_turn_durs = {}  # turn_id -> list of pause durations seen so far
        for r in sorted(rows, key=lambda r: (r["turn_id"], int(r["pause_index"]))):
            path = os.path.join(data_dir, r["audio_file"])
            if path not in cache:
                cache[path] = load_wav(path)
            x, sr = cache[path]
            prev_ends = by_turn_ends.setdefault(r["turn_id"], [])
            prev_durs = by_turn_durs.setdefault(r["turn_id"], [])
            feat = extract_features(x, sr, float(r["pause_start"]), int(r["pause_index"]),
                                     prev_pause_ends=list(prev_ends),
                                     prev_pause_durs=list(prev_durs))
            prev_ends.append(float(r["pause_end"]))
            prev_durs.append(float(r["pause_end"]) - float(r["pause_start"]))
            X.append(feat)
            y.append(1 if r["label"] == "eot" else 0)
            groups.append(f"{lang}::{r['turn_id']}")
            meta.append({
                "turn_id": r["turn_id"],
                "pause_index": int(r["pause_index"]),
                "dur": float(r["pause_end"]) - float(r["pause_start"]),
                "label": r["label"],
                "lang": lang,
            })
    return np.array(X, dtype=np.float32), np.array(y), np.array(groups), meta


def _best_operating_point(pauses):
    best = None
    for t in scorer.THRESHOLDS:
        for d in scorer.DELAYS:
            cut, lat = scorer.evaluate(pauses, t, d)
            if cut <= 0.05 and (best is None or lat < best["latency"]):
                best = {"latency": lat, "cutoff": cut, "threshold": t, "delay": d}
    if best is None:
        best = {"latency": scorer.TIMEOUT_S, "cutoff": 0.0, "threshold": 1.0, "delay": scorer.TIMEOUT_S}
    return best


def cv_delay_score(X, y, groups, meta, build_model, n_splits=5):
    """Out-of-fold mean-delay-@5%-cutoff, PER LANGUAGE, using the OFFICIAL
    scorer's sweep -- this mirrors exactly how score.py is invoked at grading
    time (once per language folder), rather than pooling languages."""
    gkf = GroupKFold(n_splits=n_splits)
    oof_p = np.zeros(len(y), dtype=np.float64)
    for tr, te in gkf.split(X, y, groups):
        scaler = StandardScaler().fit(X[tr])
        model = build_model()
        model.fit(scaler.transform(X[tr]), y[tr])
        oof_p[te] = model.predict_proba(scaler.transform(X[te]))[:, 1]

    per_lang = {}
    for lang in sorted(set(m["lang"] for m in meta)):
        pauses = [
            {"turn_id": m["turn_id"], "dur": m["dur"], "label": m["label"], "p": float(p)}
            for m, p in zip(meta, oof_p) if m["lang"] == lang
        ]
        per_lang[lang] = _best_operating_point(pauses)
    mean_latency = float(np.mean([v["latency"] for v in per_lang.values()]))
    return {"mean_latency": mean_latency, "per_lang": per_lang}, oof_p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dirs", nargs="+", default=[
        "../eot_handout/eot_data/english", "../eot_handout/eot_data/hindi"])
    ap.add_argument("--out", default="model.pkl")
    args = ap.parse_args()

    X, y, groups, meta = load_dataset(args.data_dirs)
    print(f"loaded {len(y)} pauses from {len(set(groups))} turns "
          f"({y.sum()} eot / {len(y) - y.sum()} hold)")

    candidates = {
        "logreg": lambda: LogisticRegression(max_iter=2000, C=0.5, class_weight="balanced"),
        "gboost": lambda: GradientBoostingClassifier(
            n_estimators=150, max_depth=3, learning_rate=0.03, subsample=0.8, random_state=0),
        "rf": lambda: RandomForestClassifier(
            n_estimators=300, max_depth=4, min_samples_leaf=5, class_weight="balanced", random_state=0),
    }
    results = {}
    for name, build in candidates.items():
        best, _ = cv_delay_score(X, y, groups, meta, build, n_splits=10)
        results[name] = best
        print(f"[{name}] CV mean delay (avg across langs) @<=5% cutoff: "
              f"{best['mean_latency']*1000:.0f} ms")
        for lang, r in best["per_lang"].items():
            print(f"    {lang}: {r['latency']*1000:.0f} ms (cutoff={r['cutoff']*100:.1f}%)")

    winner = min(results, key=lambda k: results[k]["mean_latency"])
    print(f"winner: {winner}")

    scaler = StandardScaler().fit(X)
    final_model = candidates[winner]()
    final_model.fit(scaler.transform(X), y)

    with open(args.out, "wb") as f:
        pickle.dump({
            "model": final_model,
            "scaler": scaler,
            "n_features": N_FEATURES,
            "model_name": winner,
            "cv_results": {k: {"mean_latency_ms": v["mean_latency"] * 1000,
                                "per_lang": {lang: {"latency_ms": r["latency"] * 1000,
                                                     "cutoff": r["cutoff"]}
                                             for lang, r in v["per_lang"].items()}}
                            for k, v in results.items()},
        }, f)
    print(f"saved model -> {args.out}")


if __name__ == "__main__":
    main()
