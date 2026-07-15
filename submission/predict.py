"""Required deliverable interface.

    python predict.py --data_dir <folder> --out predictions.csv

Loads the SAVED model (model.pkl, trained once by train.py on the two
provided language folders) and scores an unseen folder with the same
labels.csv / audio schema. Never refits.
"""
import argparse
import csv
import os
import pickle

from audio_utils import load_wav
from features import extract_features


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--out", default="predictions.csv")
    ap.add_argument("--model", default=os.path.join(os.path.dirname(__file__), "model.pkl"))
    args = ap.parse_args()

    with open(args.model, "rb") as f:
        bundle = pickle.load(f)
    model, scaler = bundle["model"], bundle["scaler"]

    rows = list(csv.DictReader(open(os.path.join(args.data_dir, "labels.csv"))))
    rows.sort(key=lambda r: (r["turn_id"], int(r["pause_index"])))
    cache = {}
    by_turn_ends = {}
    by_turn_durs = {}
    feats, keys = [], []
    for r in rows:
        path = os.path.join(args.data_dir, r["audio_file"])
        if path not in cache:
            cache[path] = load_wav(path)
        x, sr = cache[path]
        prev_ends = by_turn_ends.setdefault(r["turn_id"], [])
        prev_durs = by_turn_durs.setdefault(r["turn_id"], [])
        feats.append(extract_features(x, sr, float(r["pause_start"]), int(r["pause_index"]),
                                       prev_pause_ends=list(prev_ends),
                                       prev_pause_durs=list(prev_durs)))
        prev_ends.append(float(r["pause_end"]))
        prev_durs.append(float(r["pause_end"]) - float(r["pause_start"]))
        keys.append((r["turn_id"], r["pause_index"]))

    import numpy as np
    X = np.array(feats, dtype=np.float32)
    p = model.predict_proba(scaler.transform(X))[:, 1]

    with open(args.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["turn_id", "pause_index", "p_eot"])
        for (tid, pi), pv in zip(keys, p):
            w.writerow([tid, pi, f"{pv:.4f}"])
    print(f"wrote {len(keys)} predictions -> {args.out}")


if __name__ == "__main__":
    main()
