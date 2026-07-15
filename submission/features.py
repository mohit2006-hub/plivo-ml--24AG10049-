"""Causal feature engineering for end-of-turn detection.

For a pause at `pause_start`, every quantity below is computed strictly from
audio[0:pause_start] (enforced by only ever slicing the array up to the
`causal` cutoff below). No feature ever reads pause_end or anything after
pause_start.

Design intuition (why these, not just "silence so far"):
  - Statement-final prosody in most languages: falling/flattening pitch,
    decaying energy, and a lengthened final syllable. Continuations more
    often hold pitch/energy or even rise.
  - Raw pitch/energy differ a lot across speakers and across English/Hindi,
    so most cues are expressed RELATIVE to the speaker's own running
    statistics over the turn so far (z-scored), which is what should
    transfer to an unseen language/speaker.
  - Speaking-rate and turn-position features capture that later pauses in a
    long turn are more likely to be real ends than early ones.
"""
import numpy as np

from audio_utils import frame_energy_db, f0_contour, HOP_MS

HOP_S = HOP_MS / 1000.0

FEATURE_NAMES = [
    "energy_last150",
    "energy_prev350",
    "energy_decay",
    "energy_slope",
    "energy_z_last",
    "voiced_frac_last",
    "f0_last",
    "f0_last_z",
    "f0_slope",
    "ends_unvoiced",
    "final_voiced_run_len",
    "lengthening_ratio",
    "speech_so_far",
    "pause_index",
    "speaking_rate",
    "silence_frac_turn",
    "n_pauses_so_far_rate",
    "log_speech_so_far",
    "burst_len",
    "burst_ratio",
    "f0_range_last",
    "avg_prior_pause_dur",
    "last_prior_pause_dur",
    "zcr_last",
]
N_FEATURES = len(FEATURE_NAMES)


def _n_frames(seconds):
    return max(1, int(round(seconds * 1000 / HOP_MS)))


def _linfit_slope(y):
    if len(y) < 2:
        return 0.0
    t = np.arange(len(y), dtype=np.float32)
    t = t - t.mean()
    denom = np.sum(t * t)
    if denom <= 0:
        return 0.0
    return float(np.sum(t * (y - y.mean())) / denom)


def _voiced_runs(voiced_mask):
    """Return list of (start, end) index pairs (end exclusive) of True runs."""
    runs = []
    start = None
    for i, v in enumerate(voiced_mask):
        if v and start is None:
            start = i
        elif not v and start is not None:
            runs.append((start, i))
            start = None
    if start is not None:
        runs.append((start, len(voiced_mask)))
    return runs


def extract_features(x, sr, pause_start, pause_index, prev_pause_ends=None,
                      prev_pause_durs=None):
    """Features for the pause at `pause_start`. Uses ONLY x[0:pause_start*sr].

    `prev_pause_ends`: pause_end times of EARLIER pauses in this same turn
    (pause_index < current), oldest first. All of these are < pause_start,
    i.e. strictly in the past -- using them is causal, unlike this pause's
    OWN pause_end which is future information.
    `prev_pause_durs`: durations (pause_end - pause_start) of those same
    earlier pauses -- also fully in the past, hence causal. Every earlier
    pause in a turn is necessarily a `hold` (a turn's rows stop at its `eot`
    pause), so this carries no label leakage either.
    """
    causal = x[0:int(pause_start * sr)]
    speech_so_far = float(pause_start)
    prev_pause_ends = prev_pause_ends or []
    prev_pause_durs = prev_pause_durs or []

    # current speech-burst length: time since the last pause ended (or since
    # turn start if this is the first pause). Longer/shorter bursts relative
    # to the speaker's own average burst length are a turn-position cue.
    last_end = prev_pause_ends[-1] if prev_pause_ends else 0.0
    burst_len = max(0.0, pause_start - last_end)
    bounds = [0.0] + list(prev_pause_ends)
    prior_bursts = [b - a for a, b in zip(bounds[:-1], bounds[1:])]
    avg_prior_burst = float(np.mean(prior_bursts)) if prior_bursts else burst_len
    burst_ratio = burst_len / (avg_prior_burst + 1e-3)

    avg_prior_pause_dur = float(np.mean(prev_pause_durs)) if prev_pause_durs else 0.0
    last_prior_pause_dur = float(prev_pause_durs[-1]) if prev_pause_durs else 0.0

    if len(causal) < int(sr * 0.05):
        feat = np.zeros(N_FEATURES, dtype=np.float32)
        feat[FEATURE_NAMES.index("speech_so_far")] = speech_so_far
        feat[FEATURE_NAMES.index("pause_index")] = float(pause_index)
        feat[FEATURE_NAMES.index("burst_len")] = burst_len
        feat[FEATURE_NAMES.index("burst_ratio")] = burst_ratio
        feat[FEATURE_NAMES.index("avg_prior_pause_dur")] = avg_prior_pause_dur
        feat[FEATURE_NAMES.index("last_prior_pause_dur")] = last_prior_pause_dur
        return feat

    energy = frame_energy_db(causal, sr)          # 25ms/10ms hop, dB
    f0 = f0_contour(causal, sr)                   # 40ms/10ms hop, Hz or 0
    voiced_mask = f0 > 0

    n150 = _n_frames(0.15)
    n500 = _n_frames(0.50)

    energy_last150 = float(energy[-n150:].mean()) if len(energy) else -80.0
    prev_window = energy[-n500:-n150] if len(energy) > n150 else np.array([])
    energy_prev350 = float(prev_window.mean()) if len(prev_window) else energy_last150
    energy_decay = energy_last150 - energy_prev350
    energy_slope = _linfit_slope(energy[-n500:]) if len(energy) else 0.0

    # Normalize against ACTIVE-SPEECH frames only (top 60% by energy), so
    # leading/trailing silence in the turn-so-far doesn't wash out the
    # speaker's real dynamic range.
    if len(energy):
        active_floor = np.percentile(energy, 40)
        active = energy[energy > active_floor]
        if len(active) < 3:
            active = energy
    else:
        active = np.array([-80.0])
    turn_energy_mean = float(active.mean())
    turn_energy_std = float(active.std()) + 1e-3
    energy_z_last = (energy_last150 - turn_energy_mean) / turn_energy_std

    voiced_frac_last = float(voiced_mask[-n500:].mean()) if len(voiced_mask) else 0.0
    f0_last_window = f0[-n500:][voiced_mask[-n500:]] if len(voiced_mask) else np.array([])
    f0_range_last = float(f0_last_window.max() - f0_last_window.min()) if len(f0_last_window) >= 2 else 0.0

    voiced_f0 = f0[voiced_mask]
    f0_mean_turn = float(voiced_f0.mean()) if len(voiced_f0) else 0.0
    f0_std_turn = float(voiced_f0.std()) + 1e-3 if len(voiced_f0) else 1.0

    runs = _voiced_runs(voiced_mask)
    if runs and runs[-1][1] == len(voiced_mask):
        last_run = runs[-1]
        run_f0 = f0[last_run[0]:last_run[1]]
        f0_last = float(run_f0[-3:].mean())
        f0_slope = _linfit_slope(run_f0)
        final_voiced_run_len = (last_run[1] - last_run[0]) * HOP_S
        ends_unvoiced = 0.0
    else:
        f0_last = 0.0
        f0_slope = 0.0
        final_voiced_run_len = 0.0
        ends_unvoiced = 1.0

    f0_last_z = (f0_last - f0_mean_turn) / f0_std_turn if f0_last > 0 else 0.0

    prior_runs = runs[:-1] if (runs and runs[-1][1] == len(voiced_mask)) else runs
    run_lens = [(e - s) * HOP_S for s, e in prior_runs]
    avg_voiced_run_len_turn = float(np.mean(run_lens)) if run_lens else final_voiced_run_len
    lengthening_ratio = final_voiced_run_len / (avg_voiced_run_len_turn + 1e-3)

    silence_frac_turn = float(np.mean(energy < (turn_energy_mean - 6.0))) if len(energy) else 0.0

    # syllable-nuclei speaking-rate proxy: count local energy peaks above a
    # margin over the turn's own mean, spaced by >= 120ms (min syllable rate).
    peak_count = 0
    min_gap = _n_frames(0.12)
    last_peak = -min_gap
    thresh = turn_energy_mean + 0.5 * turn_energy_std
    for i in range(1, len(energy) - 1):
        if energy[i] > thresh and energy[i] >= energy[i - 1] and energy[i] >= energy[i + 1]:
            if i - last_peak >= min_gap:
                peak_count += 1
                last_peak = i
    speaking_rate = peak_count / max(speech_so_far, 0.2)

    n_pauses_so_far_rate = pause_index / max(speech_so_far, 0.2)

    tail150 = causal[-int(sr * 0.15):]
    if len(tail150) >= 2:
        zcr_last = float(np.mean(np.abs(np.diff(np.sign(tail150))) > 0))
    else:
        zcr_last = 0.0

    feat = np.array([
        energy_last150,
        energy_prev350,
        energy_decay,
        energy_slope,
        energy_z_last,
        voiced_frac_last,
        f0_last,
        f0_last_z,
        f0_slope,
        ends_unvoiced,
        final_voiced_run_len,
        lengthening_ratio,
        speech_so_far,
        float(pause_index),
        speaking_rate,
        silence_frac_turn,
        n_pauses_so_far_rate,
        float(np.log1p(speech_so_far)),
        burst_len,
        burst_ratio,
        f0_range_last,
        avg_prior_pause_dur,
        last_prior_pause_dur,
        zcr_last,
    ], dtype=np.float32)
    return feat
