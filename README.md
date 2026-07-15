# End-of-Turn Detection — Plivo Assignment

Predicts, at every pause in a voice-agent phone call, whether the user is
actually done talking (`eot`) or just pausing (`hold`) — using only audio
from *before* that pause, as a live agent would have to.

## Start here

Open **[`submission/SUMMARY.html`](submission/SUMMARY.html)** in a browser —
it's the overview: problem, approach, results, and an honest run log.

## Folder layout

```
plivotest/
├── README.md                  this file
├── STT_assignment.pdf/.txt    the original assignment brief
├── eot_handout.zip            the provided handout, as downloaded
├── eot_handout/                extracted handout
│   ├── eot_data/               english/ + hindi/ audio + labels.csv
│   └── starter/                provided starter kit (baseline, features, score.py)
└── submission/                 the actual deliverables
    ├── SUMMARY.html            solution writeup + results (read first)
    ├── RUNLOG.md               iteration-by-iteration log with scores
    ├── NOTES.md                signal used, failure modes, next steps
    ├── predict.py              required interface: predict.py --data_dir <folder> --out predictions.csv
    ├── predictions_english.csv / predictions_hindi.csv
    ├── model.pkl               saved trained model (predict.py loads this, never refits)
    ├── train.py                trains + cross-validates + saves model.pkl
    ├── features.py / audio_utils.py   causal feature extraction
    └── score.py                copy of the official scorer, for convenience
```

## Running it

```
cd submission
python3 -m venv ../venv && source ../venv/bin/activate   # if venv/ isn't already there
pip install numpy scipy scikit-learn pandas librosa soundfile

python predict.py --data_dir ../eot_handout/eot_data/english --out predictions_english.csv
python score.py   --data_dir ../eot_handout/eot_data/english --pred predictions_english.csv

python predict.py --data_dir ../eot_handout/eot_data/hindi --out predictions_hindi.csv
python score.py   --data_dir ../eot_handout/eot_data/hindi --pred predictions_hindi.csv
```

`venv/` (the local Python environment) is not included in the zipped copy of
this folder — it's a regenerable build artifact, not part of the submission.

## Result

| | Baseline | Held-out CV (honest estimate) |
|---|---|---|
| English | 1600 ms | **1237 ms** |
| Hindi | 850 ms | 850 ms (tied) |

Full detail and the in-sample numbers `score.py` reports on the shipped
model are in `submission/RUNLOG.md` and `submission/SUMMARY.html`.
