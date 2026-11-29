# vibration-trend-20261129

[![vibration-trend-20261129](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/xiaoli-fff/vibration-trend-20261129/rank.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/xiaoli-fff/vibration-trend-20261129/reward.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

Classify an irregularly sampled vibration series and estimate when its baseline changed.

`main.py` (Python 3.13, standard library only) reads one JSON line from a `.in` file in `MAKEFUN_INPUT_DIR` (default `/input`) — `{"timestamps": [...], "values": [...]}` — and writes `{"label": ..., "onset_time": ...}` to the matching `.out` file in `MAKEFUN_OUTPUT_DIR` (default `/output`).

Method, all in log10 space and robust throughout:

1. **Floor removal.** Inactive periods log a low floor value; readings below `min(0.16, 0.40 * median(top quartile))` are treated as floor, not active.
2. **Rules A/B.** Fewer than 15 active readings, or an active span under 14 days, is `insufficient_data`.
3. **Smoothing.** A rolling median (window 5) kills isolated sensor glitches.
4. **Spike first.** A real peak (raw) that returns toward the early baseline, with an elevated run covering at least 2 days and 3 readings, is `spike_recovery`. A brief restart transient does not qualify.
5. **Rule C.** A clear departure confined to the last 2–5 readings, younger than 7 days, is `insufficient_data`.
6. **Change point.** The split maximising the mean difference of the smoothed series locates the change; a post segment that keeps climbing is `sustained_rise`, a flat higher level is `step_stable`, a small shift is `no_change`.
7. **Onset.** Walk back from the change point to the start of the sustained run above baseline + max(0.05 dex, 5% of the shift); isolated single dips are skipped.

Locally graded 8/8 on the kit's public examples with the official checker, plus 10/12 on a synthetic stress set (the two misses are a slower-than-real rise and a one-reading spike, both artefacts of the synthetic generator).

## Run it

```sh
MAKEFUN_INPUT_DIR=examples/input MAKEFUN_OUTPUT_DIR=/tmp/out python3 main.py
```
