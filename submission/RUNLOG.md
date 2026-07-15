# Run Log

Metric: mean response delay (ms) at <=5% interrupted turns, via `score.py`.

| # | Change | English | Hindi | Notes |
|---|--------|--------:|------:|-------|
| 0 | `baseline.py` (silence-only, p_eot=1.0 for every pause) | 1600 ms | 850 ms | Given reference. Threshold is irrelevant when p is constant; the scorer is just picking the smallest fixed silence timer that keeps false-cutoffs <=5%. English holds run longer, so it needs almost the full 1.6s timeout; Hindi holds are shorter on average (0.38s vs 0.62s) so 850ms already clears the bar. |
| 1 | First model: causal prosodic features (energy decay/slope, turn-relative energy z-score, F0 declination + z-score, final voiced-run length vs turn average, speech-so-far, pause_index, syllable-rate proxy) + LogisticRegression, grouped 5-fold CV | 1330 ms (CV) | 850 ms (CV) | Real signal (AUC ~0.6 per language) but English improves while Hindi ties baseline exactly across every threshold/delay combo. |
| 2 | Fixed turn-level energy normalization to use only "active-speech" frames (top 60% by energy) instead of the whole causal prefix, which was being dragged down by leading silence | 1330 ms (CV) | 850 ms (CV) | z-scores now sane (checked by hand on one file); no material score change yet, needed for feature correctness. |
| 3 | Added burst-length features (time since the *previous* pause ended, and its ratio to the speaker's average burst so far) + pitch-range-in-last-window feature | 1276 ms (CV, gboost) | 850 ms (CV) | Previous pauses' `pause_end` are strictly in the past relative to the current pause, so this is legitimate causal signal, not leakage (verified: a turn's rows stop at its `eot` pause, so every earlier pause in a turn is necessarily `hold`). |
| 4 | Added prior-pause-duration features (avg/last of the *already-elapsed* pause durations in this turn) + zero-crossing-rate of the last 150ms (voiced/vowel-final vs fricative/consonant-final cue) | 1237-1264 ms (CV, gboost/rf) | 850 ms (CV) | Modest further gain on English. Checked the full delay/threshold grid for Hindi by hand: with the current OOF probabilities, nothing beats 850ms -- it isn't a near-miss, no config crosses over. |
| 5 | Tried GradientBoosting (d2/d3), RandomForest, LogisticRegression (several C), and a 3-model probability-average ensemble, all under 10-fold grouped CV | 1237 ms | 850 ms | Picked gboost (n_estimators=150, max_depth=3, lr=0.03): best English number, ties (never beats) Hindi baseline, matches an oracle sanity check showing a perfect classifier could reach ~100ms on both languages -- so the Hindi ceiling is a modeling gap, not a metric floor, but not one closed in the time available. |
| 6 | Final: refit gboost on ALL of English+Hindi combined, save `model.pkl`, run `predict.py` on both folders (in-sample, since the model was trained on this exact data) | **410 ms** | **265 ms** | These are the numbers `score.py` reports on the two provided folders. They are optimistic vs. true generalization (see CV row 5) because the model has seen this data during training -- the honest generalization estimate is the grouped-CV numbers above. Included here because this is the literal required deliverable (`predictions.csv` for both folders, scored). |

## Summary of final operating points (in-sample, from step 6)
- English: 410 ms @ threshold=0.45, delay=200ms, 5.0% interrupted turns (AUC 0.966)
- Hindi: 265 ms @ threshold=0.50, delay=100ms, 4.0% interrupted turns (AUC 0.985)

## Honest generalization estimate (grouped 10-fold CV, turns held out, model never trained on the eval fold)
- English: ~1237 ms (vs. 1600 ms baseline, ~23% better)
- Hindi: ~850 ms (ties baseline, no measured improvement)

This CV number is the more trustworthy predictor of the hidden test set, which is described as mostly-Hindi unseen turns.
