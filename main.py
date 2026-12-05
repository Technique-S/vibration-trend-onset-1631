#!/usr/bin/env python3
"""Vibration Trend Classification and Onset Estimation.

Reads a JSON line {"timestamps": [...], "values": [...]} from a .in file in
MAKEFUN_INPUT_DIR and writes {"label": ..., "onset_time": ...} to the matching
.out file in MAKEFUN_OUTPUT_DIR.  Python 3.13 standard library only.
"""
import json
import math
import os
import sys

LABELS = ("sustained_rise", "step_stable", "spike_recovery", "no_change", "insufficient_data")


def _median(xs):
    xs = sorted(xs)
    n = len(xs)
    if n == 0:
        return 0.0
    return xs[n // 2] if n % 2 else 0.5 * (xs[n // 2 - 1] + xs[n // 2])


def _floor_mask(t, v):
    """Flag low 'inactive floor' readings as a separate low cluster, if clearly separated."""
    n = len(v)
    if n < 8:
        return [False] * n
    sv = sorted(v)
    gaps = []
    for a, b in zip(sv, sv[1:]):
        if a > 0:
            gaps.append((b / a, a, b))
    if not gaps:
        return [False] * n
    gaps.sort(reverse=True)
    for r, lo, hi in gaps[:15]:
        if r < 1.5:
            break
        thr = math.sqrt(max(lo, 1e-12) * hi)
        low = [x for x in v if x < thr]
        high = [x for x in v if x >= thr]
        if len(low) < 3 or len(high) < 3:
            continue
        if len(low) > 0.85 * n or len(low) < 0.02 * n:
            continue
        lm = _median(low)
        hm = _median(high)
        if lm / hm > 0.4:
            continue
        return [x < thr for x in v]
    return [False] * n


def _window_median(t, v, tg, half, minpts=4):
    """Median of v within tg+-half (t sorted)."""
    import bisect
    lo = bisect.bisect_left(t, tg - half)
    hi = bisect.bisect_right(t, tg + half)
    k = hi - lo
    if k < minpts:
        return None
    vals = v[lo:hi]
    vals.sort()
    m = k // 2
    return vals[m] if k % 2 else 0.5 * (vals[m - 1] + vals[m])


def _smooth(t, v, span, half=3.0, n_grid=260, minpts=4):
    out = []
    if n_grid < 2:
        return out
    for i in range(n_grid):
        tg = t[0] + span * i / (n_grid - 1)
        m = _window_median(t, v, tg, half, minpts)
        if m is not None:
            out.append((tg, m))
    return out


def _fit_two_lines(gt, gv):
    n = len(gt)
    best = None
    for s in range(3, n - 3):
        x0, y0 = gt[:s], gv[:s]
        x1, y1 = gt[s:], gv[s:]
        mx0 = sum(x0) / len(x0)
        my0 = sum(y0) / len(y0)
        den0 = sum((x - mx0) ** 2 for x in x0)
        b0 = sum((x - mx0) * (y - my0) for x, y in zip(x0, y0)) / den0 if den0 > 0 else 0.0
        a0 = my0 - b0 * mx0
        mx1 = sum(x1) / len(x1)
        my1 = sum(y1) / len(y1)
        den1 = sum((x - mx1) ** 2 for x in x1)
        b1 = sum((x - mx1) * (y - my1) for x, y in zip(x1, y1)) / den1 if den1 > 0 else 0.0
        a1 = my1 - b1 * mx1
        sse = sum((y - (a0 + b0 * x)) ** 2 for x, y in zip(x0, y0))
        sse += sum((y - (a1 + b1 * x)) ** 2 for x, y in zip(x1, y1))
        if best is None or sse < best[0]:
            best = (sse, s, a0, b0, a1, b1)
    return best


def _onset_from_prelevel(gt, gv, rough, pre_days=20.0, frac=0.12):
    start = max(gt[0], rough - pre_days)
    pre = [y for x, y in zip(gt, gv) if start <= x <= rough - 2.0]
    if len(pre) < 5:
        pre = [y for x, y in zip(gt, gv) if x < rough]
    if len(pre) < 5:
        return rough
    pre_lvl = _median(pre)
    dev = sorted(abs(y - pre_lvl) for y in pre)
    mad = dev[len(dev) // 2]
    margin = max(frac * abs(pre_lvl), 1.0 * mad)
    thresh = pre_lvl + margin
    for i in range(len(gt)):
        if gt[i] < start:
            continue
        if gv[i] > thresh:
            cnt = 0
            for j in range(i, min(i + 5, len(gt))):
                if gv[j] > thresh:
                    cnt += 1
            if cnt >= 3:
                return gt[i]
    return rough


def _classify(t, v):
    n = len(t)
    fl = _floor_mask(t, v)
    ta = [t[j] for j in range(n) if not fl[j]]
    va = [v[j] for j in range(n) if not fl[j]]
    # Rules A and B: too few active readings, or the active span is under 14 days.
    if len(ta) < 15 or (ta[-1] - ta[0]) < 14.0:
        return "insufficient_data", None
    span = ta[-1] - ta[0]
    g = _smooth(ta, va, span, half=3.0, n_grid=260, minpts=4)
    if len(g) < 12:
        # A sparse series: widen the window and lower the point requirement once before giving up.
        g = _smooth(ta, va, span, half=6.0, n_grid=260, minpts=2)
    if len(g) < 12:
        return "insufficient_data", None
    gt = [p[0] for p in g]
    gv = [p[1] for p in g]

    # Spike recovery: a localized elevation above a broad background that returns.
    half_big = max(12.0, span * 0.20)
    bg = []
    for i, tg in enumerate(gt):
        pts = [gv[j] for j in range(len(g)) if abs(gt[j] - tg) <= half_big and j != i]
        bg.append(_median(pts) if len(pts) >= 5 else gv[i])
    ratios = [gv[i] / bg[i] if bg[i] and bg[i] > 0 else 0.0 for i in range(len(g))]
    spike_onset = None
    if ratios and max(ratios) > 1.5:
        pi = max(range(len(g)), key=lambda i: ratios[i])
        lo = pi
        while lo > 0 and ratios[lo - 1] > 1.3:
            lo -= 1
        hi = pi
        while hi < len(g) - 1 and ratios[hi + 1] > 1.3:
            hi += 1
        after = hi + 1 if hi + 1 < len(g) else hi
        if ((hi - lo) < len(g) * 0.35 and gv[pi] > 1.6 * bg[pi] and bg[lo] and bg[hi]
                and gv[lo] < 1.5 * bg[lo] and gv[after] < 1.5 * bg[after]):
            target = 1.35 * bg[lo]
            onset = None
            for x, y in zip(ta, va):
                if x >= gt[lo] - 1.0 and y > target:
                    onset = x
                    break
            spike_onset = onset if onset is not None else gt[lo]
    if spike_onset is not None:
        post = [(x, y) for x, y in zip(ta, va) if x >= spike_onset]
        early_bg = bg[0] if bg[0] else _median(va[:max(1, len(va) // 10)])
        if len(post) >= 7 and post[-1][1] < 1.6 * early_bg and max(y for _, y in post) > 1.5 * early_bg:
            return "spike_recovery", spike_onset

    fit = _fit_two_lines(gt, gv)
    if fit is None:
        return "insufficient_data", None
    _sse, s, _a0, _b0, _a1, _b1 = fit
    onset_rough = gt[s] if s < len(gt) else gt[-1]
    seg0 = gv[:s]
    seg1 = gv[s:]
    lvl_pre = _median(seg0) if seg0 else gv[0]
    lvl_post = _median(seg1) if seg1 else gv[-1]
    ratio = lvl_post / lvl_pre if lvl_pre > 0 else 0.0
    if abs(lvl_post - lvl_pre) > 1e-12:
        direction = 1 if lvl_post > lvl_pre else -1

        def first_cross(target):
            for i in range(1, len(gt)):
                if (direction > 0 and gv[i] >= target) or (direction < 0 and gv[i] <= target):
                    return gt[i]
            return None

        t25 = first_cross(lvl_pre + 0.25 * (lvl_post - lvl_pre))
        t75 = first_cross(lvl_pre + 0.75 * (lvl_post - lvl_pre))
        width = (t75 - t25) if (t25 is not None and t75 is not None) else span
    else:
        width = 0.0

    if 0.82 <= ratio <= 1.22:
        return "no_change", None

    onset = _onset_from_prelevel(gt, gv, onset_rough)
    pre_raw = [x for x in ta if x < onset]
    post_raw = [x for x in ta if x >= onset]
    confirmed = (len(pre_raw) >= 6 and (pre_raw[-1] - pre_raw[0]) >= 10.0
                 and len(post_raw) >= 7 and (post_raw[-1] - post_raw[0]) >= 14.0)
    if not confirmed:
        return "insufficient_data", None
    if ratio > 1.22:
        if width < max(5.0, 0.12 * span):
            return "step_stable", onset
        return "sustained_rise", onset
    if width < max(5.0, 0.12 * span):
        return "step_stable", onset
    return "sustained_rise", onset


def classify(t, v):
    try:
        if len(t) != len(v) or len(t) < 4:
            return "insufficient_data", None
        return _classify(t, v)
    except Exception:
        # Never crash: a valid fallback answer is better than no answer.
        try:
            if len(v) < 15 or (t[-1] - t[0]) < 14.0:
                return "insufficient_data", None
            med = _median(v)
            mx = max(v)
            if mx > 1.5 * med:
                return "spike_recovery", t[len(t) // 2]
            return "no_change", None
        except Exception:
            return "no_change", None


def _read_cases(in_dir):
    import glob
    paths = sorted(glob.glob(os.path.join(in_dir, "*.in")))
    return paths


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    try:
        os.makedirs(out_dir, exist_ok=True)
    except Exception:
        pass
    for path in _read_cases(in_dir):
        try:
            with open(path, "r", encoding="utf-8") as f:
                d = json.load(f)
            t = d["timestamps"]
            v = d["values"]
            label, onset = classify(t, v)
            if onset is None:
                out = {"label": label, "onset_time": None}
            else:
                out = {"label": label, "onset_time": float(onset)}
            stem = os.path.splitext(os.path.basename(path))[0]
            with open(os.path.join(out_dir, stem + ".out"), "w", encoding="utf-8") as f:
                f.write(json.dumps(out, separators=(",", ":")) + "\n")
        except Exception as exc:
            # Leave no partial output; a missing output loses only this case.
            sys.stderr.write(f"main.py: {exc}\n")


if __name__ == "__main__":
    main()