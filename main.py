#!/usr/bin/env python3
"""Vibration trend classification and onset estimation (make.fun bounty).

Reads MAKEFUN_INPUT_DIR/*.in (one JSON line: {"timestamps": [...], "values": [...]})
and writes matching *.out files: {"label": ..., "onset_time": ...}.

Method (log10 domain, robust throughout):
  1. Floor readings (inactive periods log a low floor value) are removed with
     threshold T = min(0.16, 0.40 * median(top half of values)).
  2. Rules A/B: <15 active readings, or active span < 14 days -> insufficient_data.
  3. Rolling-median smoothing (window 5) kills isolated glitches.
  4. Spike first: a real smoothed peak (>=0.15 dex over the early baseline)
     that returns toward the baseline, with an elevated run spanning >=2.5 days.
  5. Rule C: a clear departure (>=0.15 dex) confined to the last 2-5 readings,
     younger than 7 days -> insufficient_data.
  6. Otherwise the change point maximising the mean difference of the smoothed
     series locates the change; the post segment's shape decides sustained_rise
     (keeps climbing) / step_stable (flat higher level) / no_change.
  7. Onset: walk back from the change point to the start of the sustained run
     above baseline + max(0.05 dex, 5% of the total shift); isolated single
     dips are skipped.
"""
import json
import math
import os

LABELS = ("sustained_rise", "step_stable", "spike_recovery", "no_change",
          "insufficient_data")
CHANGES = ("sustained_rise", "step_stable", "spike_recovery")

FLOOR_ABS = 0.16          # floor values in the dev pack are all < 0.16
FLOOR_REL = 0.40          # ... and < 40% of the series' high-half median
STEP_MIN_DEX = 0.07       # ~17.5% level shift needed for a step
RISE_MIN_DEX = 0.12       # post-segment climb needed for sustained_rise
PEAK_MIN_DEX = 0.20       # peak elevation needed for a spike


def median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    m = n // 2
    return s[m] if n % 2 else 0.5 * (s[m - 1] + s[m])


def rolling_median(xs, w=5):
    n = len(xs)
    h = w // 2
    return [median(xs[max(0, i - h):min(n, i + h + 1)]) for i in range(n)]


def first_sustained(ys, level, start=0):
    """First index where the next-5 and following-5 medians exceed level."""
    m = len(ys)
    for i in range(start, m):
        nxt = ys[i:i + 5]
        fol = ys[i + 5:i + 10]
        if median(nxt) > level and (not fol or median(fol) > level):
            return i
    return -1


def walkback_onset(ta, ys, k, level):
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
        return ta[0]
    return 0.5 * (ta[j - 1] + ta[j])


def classify(ts, vs):
    n = len(ts)
    if n < 4:
        return "insufficient_data", None
    # --- 1. floor removal -----------------------------------------------
    # The top quartile (not the top half) sets the relative level, so the
    # threshold survives when active readings are a minority (rule B cases).
    top = sorted(vs)[(3 * n) // 4:]
    a_level = median(top)
    thr = min(FLOOR_ABS, FLOOR_REL * a_level)
    act = [(t, math.log10(v)) for t, v in zip(ts, vs) if v >= thr and v > 0]
    if len(act) < 15:                       # rule A
        return "insufficient_data", None
    ta = [p[0] for p in act]
    ya = [p[1] for p in act]
    if ta[-1] - ta[0] < 14.0:               # rule B
        return "insufficient_data", None
    m = len(ta)

    # --- 2. smoothing ----------------------------------------------------
    ys = rolling_median(ya, 5)

    # --- 3. early baseline ------------------------------------------------
    early_n = max(6, m // 5)
    b0 = median(ys[:early_n])

    # --- 4. spike: a real peak that returns toward the baseline ----------
    # Peak and elevated run are measured on RAW active values (smoothing
    # underestimates a sparse spike); the run must span >= 2 days with >= 3
    # readings, which a restart transient does not.
    peak_sm = max(ys)
    peak_raw = max(ya)
    lend_all = median(ys[-max(1, m // 4):])
    pk = ya.index(peak_raw)
    lo = pk
    while lo > 0 and ya[lo - 1] > b0 + 0.15:
        lo -= 1
    hi = pk
    while hi < m - 1 and ya[hi + 1] > b0 + 0.15:
        hi += 1
    elev_span = ta[hi] - ta[lo]
    # coverage: half the neighbouring gaps belong to the elevated interval too
    if lo > 0:
        elev_span += 0.5 * (ta[lo] - ta[lo - 1])
    if hi < m - 1:
        elev_span += 0.5 * (ta[hi + 1] - ta[hi])
    elev_n = sum(1 for y in ya[lo:hi + 1] if y > b0 + 0.15)
    if (peak_raw - b0 >= PEAK_MIN_DEX and peak_sm - b0 >= 0.10
            and lend_all - b0 < 0.5 * (peak_raw - b0)
            and peak_raw - lend_all >= 0.15
            and elev_span >= 2.0 and elev_n >= 3):
        level = b0 + max(0.05, 0.05 * (peak_raw - b0))
        onset = walkback_onset(ta, ys, hi, level)
        return "spike_recovery", onset

    # --- 5. rule C: clear departure confined to the last 2-5 readings ---
    j15 = first_sustained(ys, b0 + 0.15)
    if j15 >= 0:
        tail_n = m - j15
        if 2 <= tail_n <= 5:
            mid = 0.5 * (ta[j15 - 1] + ta[j15]) if j15 > 0 else ta[0]
            if ta[-1] - mid < 7.0 and ys[-1] >= b0 + 0.15:
                return "insufficient_data", None

    # --- 6. change point: max mean difference of the smoothed series -----
    pref = [0.0]
    for y in ys:
        pref.append(pref[-1] + y)
    best_k, best_d = -1, 0.0
    for k in range(6, m - 6):
        if ta[k - 1] - ta[0] < 10.0:
            continue
        if ta[-1] - ta[k] < 14.0:
            continue
        d = abs((pref[m] - pref[k]) / (m - k) - pref[k] / k)
        if d > best_d:
            best_d, best_k = d, k
    if best_k < 0:
        return "no_change", None
    k = best_k
    lpre = median(ys[:k])
    lpost = median(ys[k:])
    shift = lpost - lpre
    post = ys[k:]
    lstart = median(post[:max(1, len(post) // 4)])
    lend = median(post[-max(1, len(post) // 4):])

    # --- 7. shape + onset -------------------------------------------------
    if lend - lstart >= RISE_MIN_DEX and lend - lpre >= STEP_MIN_DEX:
        level = lpre + max(0.05, 0.05 * (lend - lpre))
        return "sustained_rise", walkback_onset(ta, ys, k, level)
    if shift >= STEP_MIN_DEX:
        level = lpre + max(0.05, 0.05 * shift)
        return "step_stable", walkback_onset(ta, ys, k, level)
    return "no_change", None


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
        if label not in CHANGES:
            onset = None
        else:
            onset = min(max(float(onset), ts[0]), ts[-1])
        stem = name[:-3]
        with open(os.path.join(out_dir, stem + ".out"), "w", encoding="utf-8") as fh:
            json.dump({"label": label, "onset_time": onset}, fh)
            fh.write("\n")


if __name__ == "__main__":
    main()
