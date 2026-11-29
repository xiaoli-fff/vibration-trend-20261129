#!/usr/bin/env python3
"""Vibration trend classification and onset estimation (make.fun bounty).

Reads MAKEFUN_INPUT_DIR/*.in (one JSON line: {"timestamps": [...], "values": [...]})
and writes matching *.out files: {"label": ..., "onset_time": ...}.

Pipeline (all work in the log10 domain, robust throughout):
  parse -> drop_floor -> gate_rules_ab -> smooth -> baseline
        -> spike test -> rule C test -> change-point scan -> shape + onset
"""
import json
import math
import os

LABELS = ("sustained_rise", "step_stable", "spike_recovery", "no_change",
          "insufficient_data")
CHANGE_LABELS = ("sustained_rise", "step_stable", "spike_recovery")

FLOOR_ABS = 0.16          # floor values in the dev pack are all < 0.16
FLOOR_REL = 0.40          # ... and < 40% of the series' high-half median
STEP_MIN_DEX = 0.07       # ~17.5% level shift needed for a step
RISE_MIN_DEX = 0.12       # post-segment climb needed for sustained_rise
PEAK_MIN_DEX = 0.20       # peak elevation needed for a spike

# Thresholds shared by the spike and rule-C tests.
DEPARTURE_DEX = 0.15      # clear departure above the early baseline
ONSET_FLOOR_DEX = 0.05    # onset walk-back level: baseline + max(0.05, 5% shift)


# --------------------------------------------------------------------------
# small numeric helpers
# --------------------------------------------------------------------------

def median(xs):
    ordered = sorted(xs)
    n = len(ordered)
    if n == 0:
        return 0.0
    mid = n // 2
    return ordered[mid] if n % 2 else 0.5 * (ordered[mid - 1] + ordered[mid])


def rolling_median(xs, w=5):
    n = len(xs)
    half = w // 2
    return [median(xs[max(0, i - half):min(n, i + half + 1)])
            for i in range(n)]


def first_sustained(ys, level, start=0):
    """First index where the next-5 and following-5 medians exceed level."""
    m = len(ys)
    for i in range(start, m):
        nxt = ys[i:i + 5]
        fol = ys[i + 5:i + 10]
        if median(nxt) > level and (not fol or median(fol) > level):
            return i
    return -1


def walkback_onset(times, ys, k, level):
    """Start of the sustained run above `level` ending at index k."""
    j = k
    skips = 0
    while j > 0:
        if ys[j - 1] >= level:
            j -= 1
            skips = 0
        elif skips < 2 and j >= 3 and ys[j - 2] >= level and ys[j - 3] >= level:
            j -= 1
            skips += 1
        else:
            break
    if j <= 0:
        return times[0]
    return 0.5 * (times[j - 1] + times[j])


def onset_level(base, shift):
    """Walk-back level: baseline plus the larger of 0.05 dex / 5% of shift."""
    return base + max(ONSET_FLOOR_DEX, 0.05 * shift)


# --------------------------------------------------------------------------
# pipeline stage 1: floor removal + rules A/B
# --------------------------------------------------------------------------

def drop_floor_readings(ts, vs):
    """Remove inactive-period floor readings; return (times, log-values).

    Threshold T = min(0.16, 0.40 * median(top quartile of values)).
    The top quartile (not the top half) sets the relative level, so the
    threshold survives when active readings are a minority (rule B cases).
    """
    n = len(ts)
    top = sorted(vs)[(3 * n) // 4:]
    threshold = min(FLOOR_ABS, FLOOR_REL * median(top))
    active = [(t, math.log10(v)) for t, v in zip(ts, vs)
              if v >= threshold and v > 0]
    times = [p[0] for p in active]
    logs = [p[1] for p in active]
    return times, logs


def gate_rules_ab(times):
    """Rules A/B: <15 active readings, or active span < 14 days -> too few."""
    if len(times) < 15:
        return False
    return times[-1] - times[0] >= 14.0


# --------------------------------------------------------------------------
# pipeline stage 2: spike test
# --------------------------------------------------------------------------

def elevated_span(times, logs, lo, hi, baseline):
    """Time span of the elevated run around a peak, half-gap padded.

    Peak and elevated run are measured on RAW active values (smoothing
    underestimates a sparse spike); the run must span >= 2 days with >= 3
    readings, which a restart transient does not.
    """
    span = times[hi] - times[lo]
    if lo > 0:
        span += 0.5 * (times[lo] - times[lo - 1])
    if hi < len(times) - 1:
        span += 0.5 * (times[hi + 1] - times[hi])
    count = sum(1 for y in logs[lo:hi + 1] if y > baseline + DEPARTURE_DEX)
    return span, count


def detect_spike(times, logs, smoothed, baseline):
    """Spike test: a real peak that returns toward the baseline.

    Returns the onset time if the series is a spike_recovery, else None.
    """
    m = len(times)
    peak_smooth = max(smoothed)
    peak_raw = max(logs)
    late_level = median(smoothed[-max(1, m // 4):])
    peak_idx = logs.index(peak_raw)
    lo = peak_idx
    while lo > 0 and logs[lo - 1] > baseline + DEPARTURE_DEX:
        lo -= 1
    hi = peak_idx
    while hi < m - 1 and logs[hi + 1] > baseline + DEPARTURE_DEX:
        hi += 1
    span, count = elevated_span(times, logs, lo, hi, baseline)
    is_spike = (peak_raw - baseline >= PEAK_MIN_DEX
                and peak_smooth - baseline >= 0.10
                and late_level - baseline < 0.5 * (peak_raw - baseline)
                and peak_raw - late_level >= DEPARTURE_DEX
                and span >= 2.0 and count >= 3)
    if not is_spike:
        return None
    level = onset_level(baseline, peak_raw - baseline)
    return walkback_onset(times, smoothed, hi, level)


# --------------------------------------------------------------------------
# pipeline stage 3: rule C (late, confined departure)
# --------------------------------------------------------------------------

def is_late_departure(times, smoothed, baseline):
    """Rule C: a clear departure confined to the last 2-5 readings,
    younger than 7 days -> insufficient_data."""
    m = len(times)
    j = first_sustained(smoothed, baseline + DEPARTURE_DEX)
    if j < 0:
        return False
    tail_n = m - j
    if not 2 <= tail_n <= 5:
        return False
    midpoint = 0.5 * (times[j - 1] + times[j]) if j > 0 else times[0]
    return times[-1] - midpoint < 7.0 and smoothed[-1] >= baseline + DEPARTURE_DEX


# --------------------------------------------------------------------------
# pipeline stage 4: change-point scan + post-segment shape
# --------------------------------------------------------------------------

def find_change_point(times, smoothed):
    """Index k maximising the mean difference of the smoothed series.

    Candidates need >= 10 days of history before k and >= 14 days after k.
    Returns -1 when no candidate qualifies.
    """
    m = len(times)
    prefix = [0.0]
    for y in smoothed:
        prefix.append(prefix[-1] + y)
    best_k, best_d = -1, 0.0
    for k in range(6, m - 6):
        if times[k - 1] - times[0] < 10.0:
            continue
        if times[-1] - times[k] < 14.0:
            continue
        d = abs((prefix[m] - prefix[k]) / (m - k) - prefix[k] / k)
        if d > best_d:
            best_d, best_k = d, k
    return best_k


def shape_after_change(times, smoothed, k, baseline):
    """Decide sustained_rise / step_stable / no_change from the post segment."""
    pre_level = median(smoothed[:k])
    post_level = median(smoothed[k:])
    shift = post_level - pre_level
    post = smoothed[k:]
    start_level = median(post[:max(1, len(post) // 4)])
    end_level = median(post[-max(1, len(post) // 4):])
    if (end_level - start_level >= RISE_MIN_DEX
            and end_level - pre_level >= STEP_MIN_DEX):
        return "sustained_rise", onset_level(pre_level, end_level - pre_level)
    if shift >= STEP_MIN_DEX:
        return "step_stable", onset_level(pre_level, shift)
    return "no_change", None


# --------------------------------------------------------------------------
# top-level classifier: runs the pipeline in order
# --------------------------------------------------------------------------

def classify(ts, vs):
    if len(ts) < 4:
        return "insufficient_data", None

    times, logs = drop_floor_readings(ts, vs)
    if not gate_rules_ab(times):
        return "insufficient_data", None

    smoothed = rolling_median(logs, 5)
    m = len(times)
    early_n = max(6, m // 5)
    baseline = median(smoothed[:early_n])

    spike_onset = detect_spike(times, logs, smoothed, baseline)
    if spike_onset is not None:
        return "spike_recovery", spike_onset

    if is_late_departure(times, smoothed, baseline):
        return "insufficient_data", None

    k = find_change_point(times, smoothed)
    if k < 0:
        return "no_change", None

    label, level = shape_after_change(times, smoothed, k, baseline)
    if label == "no_change":
        return "no_change", None
    return label, walkback_onset(times, smoothed, k, level)


# --------------------------------------------------------------------------
# CLI: one JSON line per .in file, one .out file per input
# --------------------------------------------------------------------------

def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    names = [f for f in sorted(os.listdir(in_dir)) if f.endswith(".in")]
    for name in names:
        with open(os.path.join(in_dir, name), "r", encoding="utf-8") as fh:
            data = json.load(fh)
        ts = data["timestamps"]
        vs = data["values"]
        label, onset = classify(ts, vs)
        if label not in CHANGE_LABELS:
            onset = None
        else:
            onset = min(max(float(onset), ts[0]), ts[-1])
        stem = name[:-3]
        with open(os.path.join(out_dir, stem + ".out"), "w", encoding="utf-8") as fh:
            json.dump({"label": label, "onset_time": onset}, fh)
            fh.write("\n")


if __name__ == "__main__":
    main()
