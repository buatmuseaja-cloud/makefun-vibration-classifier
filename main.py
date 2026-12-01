"""Vibration trend classification and onset estimation.

Reads one JSON line (timestamps + values) from MAKEFUN_INPUT_DIR/<id>.in,
writes one JSON line {"label": ..., "onset_time": ...} to
MAKEFUN_OUTPUT_DIR/<id>.out. Python 3.13 stdlib only, deterministic.
"""
import json
import math
import os
import sys


def median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    m = n // 2
    if n % 2:
        return s[m]
    return 0.5 * (s[m - 1] + s[m])


def mad(xs, med):
    return median([abs(x - med) for x in xs])


def linreg_slope(xs, ys):
    """Least-squares slope of ys vs xs (both lists, same length)."""
    n = len(xs)
    if n < 2:
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) * (x - mx) for x in xs)
    if sxx <= 0.0:
        return 0.0
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    return sxy / sxx


def classify(ts, vs):
    n = len(ts)

    # ---- 1. Floor detection -------------------------------------------
    # The inactive floor is a tight, very low cluster. Find the largest
    # multiplicative gap between consecutive sorted values in the lower
    # half; a genuine floor sits well below the operating median.
    sv = sorted(vs)
    med_all = median(vs)
    best_ratio = 1.0
    best_k = -1
    for k in range(1, n - 1):
        if k + 1 > n // 2:
            break
        if sv[k] <= 0.0:
            continue
        ratio = sv[k + 1] / sv[k]
        if ratio > best_ratio:
            best_ratio = ratio
            best_k = k
    floor_cut = None
    if best_k >= 0 and best_ratio > 1.4 and sv[best_k] < 0.5 * med_all:
        floor_cut = sv[best_k]

    is_active = [True] * n
    if floor_cut is not None:
        is_active = [v > floor_cut for v in vs]

    # ---- glitch reclassification --------------------------------------
    # A floor-valued reading flanked by active readings (within +-2
    # indices) is an isolated sensor glitch during an active period:
    # it counts as active for rules A/B/C but is excluded from the
    # baseline estimation.
    is_glitch = [False] * n
    for i in range(n):
        if not is_active[i]:
            left = any(is_active[j] for j in range(max(0, i - 2), i))
            right = any(is_active[j] for j in range(i + 1, min(n, i + 3)))
            if left and right:
                is_glitch[i] = True
                is_active[i] = True

    act_idx = [i for i in range(n) if is_active[i]]
    base_idx = [i for i in act_idx if not is_glitch[i]]

    # ---- 2. Rules A / B (precedence regardless of shape) --------------
    n_act = len(act_idx)
    if n_act < 15:
        return "insufficient_data", None
    t_first = ts[act_idx[0]]
    t_last = ts[act_idx[-1]]
    if t_last - t_first < 14.0:
        return "insufficient_data", None

    # ---- 3. Baseline (log space, active readings only) ----------------
    # y = ln v for non-glitch active readings, in time order.
    by = [math.log(vs[i]) for i in base_idx]
    bt = [ts[i] for i in base_idx]
    nb = len(by)
    m0 = max(5, nb // 5)
    first_ys = by[:m0]
    l0 = median(first_ys)
    sig = 1.4826 * mad(first_ys, l0)
    # One round of sigma clipping: a brief transient inside the first
    # portion must not inflate the noise estimate and hide a real step.
    if sig > 0.0:
        kept = [y for y in first_ys if abs(y - l0) <= 2.5 * sig]
        if len(kept) >= 5:
            l0 = median(kept)
            sig = 1.4826 * mad(kept, l0)
    if sig < 0.03:
        sig = 0.03
    # The departure threshold: 2.0 sigma, but never below 0.15 in log
    # space, so that negligible drift (a slow ~10% creep) is not a change.
    thr = max(2.0 * sig, 0.15)

    # ---- Departure episodes -------------------------------------------
    # An elevated reading is one with y > l0 + thr. Group consecutive
    # elevated readings into episodes, bridging gaps of up to 5 readings
    # (noise dips / sparse sampling). An episode is significant when it
    # holds >= 2 elevated readings spanning >= 2 days AND the median
    # level across the episode span is itself elevated -- that last
    # check rejects a borderline level whose readings only randomly
    # flick above the threshold. The span rule filters out brief
    # restart transients (a few readings, under a day) and lone glitches
    # while keeping real steps, rises and spikes.
    elev = [k for k in range(nb) if by[k] > l0 + thr]
    episodes = []
    for k in elev:
        if episodes and k - episodes[-1][-1] <= 5:
            episodes[-1].append(k)
        else:
            episodes.append([k])

    # ---- Rule C pre-check ---------------------------------------------
    # A departure only at the very end with 2-5 elevated readings and
    # last-active minus the midpoint (last pre-departure active, first
    # elevated tail) under 7 days is insufficient_data -- even when the
    # tail is too short (under 2 days) to count as a significant
    # episode. This runs before the significance filter, which would
    # otherwise discard such a tail as no_change.
    if len(episodes) == 1:
        ep = episodes[0]
        if 2 <= len(ep) <= 5 and bt[ep[-1]] >= t_last - 3.0:
            first_tail = bt[ep[0]]
            last_pre = bt[ep[0] - 1] if ep[0] > 0 else first_tail
            midpoint = 0.5 * (last_pre + first_tail)
            if t_last - midpoint < 7.0:
                return "insufficient_data", None

    sig_eps = []
    for ep in episodes:
        if len(ep) >= 2 and bt[ep[-1]] - bt[ep[0]] >= 2.0:
            span_ys = by[ep[0]:ep[-1] + 1]
            if median(span_ys) > l0 + thr:
                sig_eps.append(ep)
    if not sig_eps:
        return "no_change", None

    # L_end: median of y over the last 20% of the active time span.
    span = t_last - t_first
    cut = t_last - 0.2 * span
    last_ys = [by[k] for k in range(nb) if bt[k] >= cut]
    if not last_ys:
        last_ys = [by[-1]]
    last_ts = [bt[k] for k in range(nb) if bt[k] >= cut]
    if not last_ts:
        last_ts = [bt[-1]]
    l_end = median(last_ys)

    # Onset: for a persistent change the onset is the start of the last
    # significant episode (the one that leads to the final level); for a
    # recovered elevation it is the start of the first one.
    if l_end > l0 + thr:
        ep = sig_eps[-1]
    else:
        ep = sig_eps[0]
    onset_i = ep[0]
    onset_t = bt[onset_i]

    # ---- 5. Rule C check (before finalising a change label) -----------
    # Departure only at the very end with 2-5 elevated active readings
    # and last-active minus the midpoint of (last pre-departure active,
    # first elevated tail) under 7 days -> insufficient_data.
    # Time calculations use the full active timestamps (glitches kept);
    # the elevated-reading count excludes glitches.
    n_tail = sum(1 for k in range(nb) if k >= onset_i and by[k] > l0 + thr)
    if 2 <= n_tail <= 5:
        act_t = [ts[i] for i in act_idx]
        pos = 0
        while pos < len(act_t) and act_t[pos] < onset_t:
            pos += 1
        if pos < len(act_t):
            first_tail = act_t[pos]
            last_pre = act_t[pos - 1] if pos > 0 else act_t[0]
            midpoint = 0.5 * (last_pre + first_tail)
            if act_t[-1] - midpoint < 7.0:
                return "insufficient_data", None

    # ---- 4. Label ------------------------------------------------------
    if l_end > l0 + thr:
        # Persistent elevation: is the level still rising at the end,
        # or has it plateaued? Fit the slope over the second half of
        # the post-onset span only -- the first half holds the step
        # transition itself, which would fake a positive slope.
        mid_t = onset_t + 0.5 * (t_last - onset_t)
        end_ys = [by[k] for k in range(nb) if bt[k] >= mid_t]
        end_ts = [bt[k] for k in range(nb) if bt[k] >= mid_t]
        if len(end_ts) >= 2:
            slope = linreg_slope(end_ts, end_ys)
            rise = slope * (end_ts[-1] - end_ts[0])
        else:
            slope = 0.0
            rise = 0.0
        if slope > 0.0 and rise > max(thr / 2.0, 0.05):
            return "sustained_rise", onset_t
        return "step_stable", onset_t
    # Level recovered to (or below) the baseline: a significant episode
    # means a spike that peaked and recovered.
    return "spike_recovery", onset_t


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    # The harness mounts exactly one case; take the first .in file.
    names = sorted(fn for fn in os.listdir(in_dir) if fn.endswith(".in"))
    if not names:
        return 0
    name = names[0]
    stem = name[:-3]
    with open(os.path.join(in_dir, name), "r", encoding="utf-8") as f:
        data = json.loads(f.read())
    ts = data["timestamps"]
    vs = data["values"]
    label, onset = classify(ts, vs)
    out = {"label": label, "onset_time": onset}
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, stem + ".out"), "w", encoding="utf-8") as f:
        f.write(json.dumps(out) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
