#!/usr/bin/env python3
"""Vibration Trend Classification and Onset Estimation.

Reads one UTF-8 JSON line from a .in file in MAKEFUN_INPUT_DIR
(default /input) with keys "timestamps" and "values" (equal-length arrays
of positive amplitudes sampled at strictly increasing elapsed days), and
writes one UTF-8 JSON line to the matching .out file in MAKEFUN_OUTPUT_DIR
(default /output) with keys "label" and "onset_time".

Labels: sustained_rise, step_stable, spike_recovery, no_change,
insufficient_data.

Method (log-space throughout, since amplitudes are compared by ratio):
  1. Split inactive "floor" readings from active readings: the floor is a
     tight cluster far below the active level, separated by a large gap in
     sorted log-values. A single extreme reading never counts as a floor
     cluster (it is a glitch).
  2. Re-add isolated floor readings flanked by active readings when the
     floor cluster is tiny (glitches), so they count toward the active
     reading total.
  3. Trim shape outliers (a reading far from the median of its neighbours)
     for fitting, but keep them for active-reading counts.
  4. Rules A/B: fewer than 15 active readings, or an active span under
     14 days, is insufficient_data.
  5. Fit three models by least squares in O(n) via prefix sums: a flat
     level, a single step, and a continuous two-line (pre-slope +
     post-slope) fit. Levels are medians (robust to noise).
  6. A spike is a run of >=2 consecutive active readings clearly above
     baseline whose level afterwards returns to near baseline.
  7. A rise is a two-line fit clearly better than the step fit with a
     positive post-slope; its onset is the breakpoint shifted later by
     half the pre-onset level wander divided by the slope (the least
     squares breakpoint is biased early by baseline wander).
  8. A step's onset is where the smoothed level crosses the midpoint
     between the pre- and post-step medians.
  9. Rule C (confirmation): a change needs >=6 active readings spanning
     >=10 days before onset and >=7 spanning >=14 days after it, and a
     series ending in a small unconfirmed elevation is insufficient_data.

Standard library only. O(n) time and memory.
"""

import json
import math
import os
import sys

LABELS = (
    "sustained_rise",
    "step_stable",
    "spike_recovery",
    "no_change",
    "insufficient_data",
)


def median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])


def split_floor(t, v):
    """Return (active_flags, n_floor). The floor is the tight low cluster
    separated from the active level by a gap >= 1.0 in log space (or a
    0.4..1.0 gap when the low cluster interleaves in time with the active
    readings). A gap whose low side is a single reading is a glitch, not a
    floor cluster, and is ignored."""
    n = len(v)
    ly = [math.log(x) for x in v]
    pairs = sorted((ly[i], t[i], i) for i in range(n))

    def valid(j):
        hi = n - (j + 1)
        return hi >= 4 and hi >= 0.05 * n

    cut = None
    for j in range(n - 1):
        g = pairs[j + 1][0] - pairs[j][0]
        if g >= 1.0 and valid(j) and (j + 1) >= 2:
            # A big step's low level also forms a gap, so a gap alone does
            # not prove a floor. Call it a floor only if the gap is huge
            # (>= 2.0 log units) or the low cluster time-overlaps the high
            # cluster (interleaved floor readings). A step's low cluster is
            # entirely before its high cluster, so it fails both tests.
            low_t = [p[1] for p in pairs[:j + 1]]
            up_t = [p[1] for p in pairs[j + 1:]]
            overlap = min(up_t) < max(low_t) and min(low_t) < max(up_t)
            if g >= 2.0 or overlap:
                cut = (pairs[j][0] + pairs[j + 1][0]) / 2
                break
    if cut is None:
        best = None
        for j in range(n - 1):
            g = pairs[j + 1][0] - pairs[j][0]
            if 0.4 <= g < 1.0 and valid(j) and (j + 1) >= 2:
                if best is None or g > best[0]:
                    best = (g, j)
        if best is not None:
            j = best[1]
            thr = (pairs[j][0] + pairs[j + 1][0]) / 2
            low = [pairs[k] for k in range(j + 1)]
            up = [pairs[k] for k in range(j + 1, n)]
            lt = [p[1] for p in low]
            ut = [p[1] for p in up]
            if len(lt) >= 2 and len(ut) >= 2:
                inside_low = sum(1 for x in lt if min(ut) <= x <= max(ut))
                inside_up = sum(1 for x in ut if min(lt) <= x <= max(lt))
                if inside_low >= 2 and inside_up >= 2:
                    cut = thr
    if cut is None:
        return [True] * n, 0
    act = [ly[i] >= cut for i in range(n)]
    return act, sum(1 for a in act if not a)


def readd_glitches(act, nfloor):
    """A tiny floor cluster (<=3 readings) whose readings are each flanked
    by active readings is a glitch, not an inactive period: count them."""
    if nfloor > 3:
        return act
    act = list(act)
    for i in range(len(act)):
        if not act[i]:
            prev = act[i - 1] if i > 0 else False
            nxt = act[i + 1] if i + 1 < len(act) else False
            if prev and nxt:
                act[i] = True
    return act


def trim_shape(ys):
    """Drop readings deviating > 0.8 (log units) from the median of their
    +-3 neighbours. Used for fitting only; counts use the active set."""
    m = len(ys)
    keep = [True] * m
    for i in range(m):
        lo = max(0, i - 3)
        hi = min(m, i + 4)
        neigh = [ys[j] for j in range(lo, hi) if j != i]
        if neigh and abs(ys[i] - median(neigh)) > 0.8:
            keep[i] = False
    return keep


def solve3(A, b):
    M = [row[:] + [bb] for row, bb in zip(A, b)]
    for c in range(3):
        p = max(range(c, 3), key=lambda r: abs(M[r][c]))
        if abs(M[p][c]) < 1e-12:
            return None
        M[c], M[p] = M[p], M[c]
        for r in range(3):
            if r != c:
                f = M[r][c] / M[c][c]
                for cc in range(c, 4):
                    M[r][cc] -= f * M[c][cc]
    return [M[i][3] / M[i][i] for i in range(3)]


def prefix(ts, ys):
    P = [(0, 0.0, 0.0, 0.0, 0.0, 0.0)]
    for i in range(len(ts)):
        p = P[-1]
        tt = ts[i]
        y = ys[i]
        P.append((p[0] + 1, p[1] + tt, p[2] + tt * tt,
                  p[3] + tt * y, p[4] + y, p[5] + y * y))
    return P


def _seg(P, a, b):
    A = P[a]
    B = P[b]
    return tuple(B[j] - A[j] for j in range(6))


def step_fit(ts, ys, P):
    """Best single-step fit (two flat levels). Returns (sse, split_index)."""
    m = len(ts)
    best = (float("inf"), None)
    for k in range(4, m - 3):
        n1, _st1, _stt1, _sty1, sy1, syy1 = _seg(P, 0, k)
        n2, _st2, _stt2, _sty2, sy2, syy2 = _seg(P, k, m)
        mu1 = sy1 / n1
        mu2 = sy2 / n2
        sse = (syy1 - n1 * mu1 * mu1) + (syy2 - n2 * mu2 * mu2)
        if sse < best[0]:
            best = (sse, k)
    return best


def twoline_fit(ts, ys, P):
    """Best continuous two-line fit y = a + b1*t + b2*max(0, t-tau).
    Returns (sse, tau_index, a, b1, b2). For very long series the
    breakpoint candidates are subsampled (at most ~2000) so a 30000-point
    case stays well under the time cap; the spacing stays far below the
    4-day onset tolerance."""
    m = len(ts)
    n, St, Stt, Sty, Sy, Syy = _seg(P, 0, m)
    best = (float("inf"), None, None, None, None)
    cands = range(4, m - 3)
    if m > 2000:
        step = max(1, (m - 7) // 2000)
        cands = range(4, m - 3, step)
    for k in cands:
        tau = ts[k]
        cp, stp, sttp, styp, syp, _syyp = _seg(P, k, m)
        Su = stp - cp * tau
        Suu = sttp - 2 * tau * stp + cp * tau * tau
        Sut = sttp - tau * stp
        Suy = styp - tau * syp
        A = [[n, St, Su], [St, Stt, Sut], [Su, Sut, Suu]]
        bb = [Sy, Sty, Suy]
        sol = solve3(A, bb)
        if sol is None:
            continue
        a, b1, b2 = sol
        sse = Syy - a * Sy - b1 * Sty - b2 * Suy
        if sse < best[0]:
            best = (sse, k, a, b1, b2)
    return best


def spike_run(ts, ys, b0, span0, span1):
    """Onset of the first spike-like run, or None. A run is >=2 consecutive
    readings above b0+0.3 whose maximum exceeds b0+0.55, starting after the
    first 15% of the span, with the level after the run returning to near
    baseline (<= b0+0.25 and <= b0 + half the peak elevation)."""
    m = len(ts)
    if m < 10:
        return None
    t_start = span0 + 0.15 * (span1 - span0)
    i = 0
    while i < m:
        if ys[i] > b0 + 0.3 and ts[i] >= t_start:
            j = i
            while j < m and ys[j] > b0 + 0.3:
                j += 1
            if j - i >= 2:
                peak = max(ys[i:j])
                if peak > b0 + 0.55:
                    post = ys[j:j + 8]
                    post_level = median(post) if post else ys[-1]
                    if (post_level - b0 <= 0.25
                            and post_level - b0 <= 0.5 * (peak - b0)):
                        return 0.5 * (ts[i - 1] + ts[i]) if i > 0 else ts[i]
            i = j
        else:
            i += 1
    return None


def refine_step_onset(ts, ys, k1):
    """Onset = midpoint where the smoothed level (rolling median, width 5)
    crosses the midpoint between the pre- and post-step medians, searching
    near the least-squares split; requires two consecutive crossings."""
    pre_med = median(ys[:k1])
    post_med = median(ys[k1:])
    mid = 0.5 * (pre_med + post_med)
    m = len(ts)
    L = []
    for i in range(m):
        lo = max(0, i - 2)
        hi = min(m, i + 3)
        L.append(median(ys[lo:hi]))
    lo_i = max(1, k1 - 10)
    hi_i = min(m - 2, k1 + 10)
    for j in range(lo_i, hi_i + 1):
        if post_med > pre_med:
            if L[j] >= mid and L[j + 1] >= mid:
                return 0.5 * (ts[j - 1] + ts[j])
        else:
            if L[j] <= mid and L[j + 1] <= mid:
                return 0.5 * (ts[j - 1] + ts[j])
    return 0.5 * (ts[k1 - 1] + ts[k1])


def tail_check(label, ats, ays):
    """If the series ends in a small unconfirmed elevation (>=2 of the last
    readings >= 0.5 log units above the earlier baseline, with the last
    reading elevated), the departure is unconfirmed -> insufficient_data."""
    if len(ats) < 10:
        return label, None
    t_last = ats[-1]
    pre = [ays[i] for i in range(len(ats)) if ats[i] < t_last - 10]
    tail = [ays[i] for i in range(len(ats)) if ats[i] >= t_last - 10]
    if len(pre) < 6 or len(tail) < 2:
        return label, None
    bpre = median(pre)
    elev = [y for y in tail if y > bpre + 0.5]
    if len(elev) >= 2 and tail[-1] > bpre + 0.5:
        return "insufficient_data", None
    return label, None


def finish(label, onset, ats):
    """Rule C: a change needs >=6 active readings spanning >=10 days before
    onset and >=7 spanning >=14 days after it."""
    pre = [x for x in ats if x < onset]
    post = [x for x in ats if x >= onset]
    ok_pre = len(pre) >= 6 and (len(pre) < 2 or pre[-1] - pre[0] >= 10)
    ok_post = len(post) >= 7 and (len(post) < 2 or post[-1] - post[0] >= 14)
    if not (ok_pre and ok_post):
        return "insufficient_data", None
    return label, onset


def classify(ts_in, v_in):
    t = list(ts_in)
    v = list(v_in)
    n = len(t)
    if n < 4:
        return "insufficient_data", None
    act, nfloor = split_floor(t, v)
    act = readd_glitches(act, nfloor)
    aidx = [i for i in range(n) if act[i]]
    # Rules A/B: too few active readings, or too short an active span.
    if len(aidx) < 15 or (t[aidx[-1]] - t[aidx[0]]) < 14:
        return "insufficient_data", None
    ats = [t[i] for i in aidx]
    ays = [math.log(v[i]) for i in aidx]
    keep = trim_shape(ays)
    ts = [ats[i] for i in range(len(ats)) if keep[i]]
    ys = [ays[i] for i in range(len(ays)) if keep[i]]
    m = len(ts)
    if m < 8:
        return "insufficient_data", None
    P = prefix(ts, ys)
    k1n = min(8, max(4, m // 4))
    b0 = median(ys[:k1n])
    e = median(ys[-8:])
    end_rise = e - b0
    # Spike first: shape-based, independent of the step fit. Run on the
    # untrimmed active series so short spikes are not trimmed away.
    sp = spike_run(ats, ays, b0, ats[0], ats[-1])
    if sp is not None:
        return finish("spike_recovery", sp, ats)
    sse_step, k1 = step_fit(ts, ys, P)
    if k1 is None:
        return "no_change", None
    step_diff = median(ys[k1:]) - median(ys[:k1])
    sse2, k2, _a2, _b1, b2 = twoline_fit(ts, ys, P)
    rise_total = 0.0
    tau2 = None
    if k2 is not None and b2 is not None and b2 > 0:
        tau2 = ts[k2]
        rise_total = b2 * (ts[-1] - tau2)
    if step_diff < 0.15 and end_rise < 0.25:
        return tail_check("no_change", ats, ays)
    if (tau2 is not None and b2 > 0 and rise_total >= 0.25
            and sse2 < 0.8 * sse_step):
        # Least-squares breakpoint is biased early by baseline wander;
        # shift it later by half the pre-onset wander over the slope.
        pre2 = [ys[j] for j in range(len(ts)) if ts[j] < tau2]
        onset = tau2
        if len(pre2) >= 5:
            L = []
            h = 2
            for i in range(len(pre2)):
                lo = max(0, i - h)
                hi = min(len(pre2), i + h + 1)
                L.append(median(pre2[lo:hi]))
            prange = max(L) - min(L)
            onset = tau2 + min(0.5 * prange / b2, 10.0)
        onset = min(max(onset, ts[0]), ts[-1])
        return finish("sustained_rise", onset, ats)
    onset = refine_step_onset(ts, ys, k1)
    return finish("step_stable", onset, ats)


def process_file(in_path, out_path):
    with open(in_path, "r", encoding="utf-8") as fh:
        line = ""
        for raw in fh:
            if raw.strip():
                line = raw
                break
    try:
        data = json.loads(line)
        ts = data["timestamps"]
        vs = data["values"]
    except Exception:
        return {"label": "insufficient_data", "onset_time": None}
    # Keep only finite, positive readings (spec guarantees these, but be
    # defensive: a bad reading must not crash the run).
    pairs = []
    for tt, vv in zip(ts, vs):
        try:
            tf = float(tt)
            vf = float(vv)
        except (TypeError, ValueError):
            continue
        if math.isfinite(tf) and math.isfinite(vf) and vf > 0:
            pairs.append((tf, vf))
    if len(pairs) < 4:
        return {"label": "insufficient_data", "onset_time": None}
    pairs.sort(key=lambda p: p[0])
    t = [p[0] for p in pairs]
    v = [p[1] for p in pairs]
    label, onset = classify(t, v)
    if label in ("no_change", "insufficient_data"):
        onset = None
    elif onset is not None:
        onset = float(onset)
        onset = min(max(onset, t[0]), t[-1])
        if not math.isfinite(onset):
            onset = None
            label = "insufficient_data"
    return {"label": label, "onset_time": onset}


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    try:
        names = sorted(os.listdir(in_dir))
    except OSError as exc:
        print(f"cannot list input dir {in_dir}: {exc}", file=sys.stderr)
        return 1
    for name in names:
        if not name.endswith(".in"):
            continue
        stem = name[:-3]
        in_path = os.path.join(in_dir, name)
        out_path = os.path.join(out_dir, stem + ".out")
        try:
            result = process_file(in_path, out_path)
        except Exception as exc:  # never fail the whole batch on one case
            print(f"{name}: {exc}", file=sys.stderr)
            result = {"label": "insufficient_data", "onset_time": None}
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(result) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
