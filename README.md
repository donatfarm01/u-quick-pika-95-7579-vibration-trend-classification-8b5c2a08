# Vibration Trend Classification and Onset Estimation

Entry for the make.fun bounty
`u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08`.

Given a series of vibration amplitude readings over time, classify the
trend and estimate when the change started.

## Labels

- `sustained_rise` — the level rises gradually and keeps rising.
- `step_stable` — the level jumps to a new value and stays there.
- `spike_recovery` — the level spikes up and then returns to baseline.
- `no_change` — no meaningful departure from the baseline.
- `insufficient_data` — too few active readings, too short an active
  span, or a departure that is not confirmed by later readings.

For a change, `onset_time` is the estimated start of the departure, in
the same elapsed-days units as the input timestamps. Otherwise it is
`null`.

## How to run

```bash
python3 main.py
```

`main.py` reads every `.in` file in `MAKEFUN_INPUT_DIR` (default
`/input`) and writes the matching `.out` file in `MAKEFUN_OUTPUT_DIR`
(default `/output`). Each `.in` file holds one UTF-8 JSON line with
keys `timestamps` and `values`; each `.out` file holds one UTF-8 JSON
line with keys `label` and `onset_time`.

```bash
MAKEFUN_INPUT_DIR=/path/to/input MAKEFUN_OUTPUT_DIR=/path/to/output python3 main.py
```

Python 3.13, standard library only. No third-party dependencies.

## Method (summary)

All analysis is done in log space, since amplitudes are compared by
ratio. Inactive "floor" readings (a tight cluster far below the active
level) are separated from active readings — a floor gap must be huge or
the low cluster must time-overlap the active cluster, so a large step
is never mistaken for a floor. Isolated glitch readings are re-added to
the active count, and shape outliers are trimmed for fitting only.

Three models are fitted by least squares in O(n) time via prefix sums:
a flat level, a single step, and a continuous two-line fit (pre-slope
plus post-slope). A spike is a run of clearly elevated readings whose
level afterwards returns to near baseline. A rise is a two-line fit
clearly better than the step fit, with its breakpoint corrected for the
early bias that baseline wander causes. A step's onset is where the
smoothed level crosses the midpoint between the pre- and post-step
medians. A change is only reported when it is confirmed by enough
active readings before and after onset.

## Files

- `main.py` — the entry (standard library only).
- `README.md` — this file.
- `LICENSE` — MIT license.
