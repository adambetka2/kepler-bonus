"""Transit by transit: the search's own statistic of every transit of a signal, and the transit gate's metrics.

After the Kepler DR25 Robovetter's individual transit metrics (Thompson et al. 2018, A.3.7): a signal's MES is taken
apart into its transits, those on glitch days are dropped, and the signal is judged by what is left. Each transit is the
whitened numerator and denominator the search summed, so sum(num) / sqrt(sum(den)) is its MES. The glitch days
(photometry/glitch-days.json, one list per lane, calibration/transit_gate.py) are mission bins of about three hours
in which unusually many light curves dip, and how strongly the survey's detections pile up in each bin.
"""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

GLITCH_DAYS = Path(__file__).resolve().parents[1] / "photometry/glitch-days.json"
# A transit is dropped when this share of its bins is bad.
BAD_SHARE = 0.25
# Chases: the nearest |SES| of FEATURE of the transit's, beyond NEAR durations and within SPAN of the period.
NEAR, SPAN, FEATURE = 1.5, 0.1, 0.6
NAMES = (
    "transits", "transits_good", "transits_mes", "transits_share_left", "transits_rest_ratio",
    "transits_brightening", "transits_chases", "transits_glitch_excess",
)  # fmt: skip


@lru_cache(maxsize=1)
def glitch_days():
    """(first day, bin width, {lane: bad bins}, {lane: log excess of detections})."""
    record = json.loads(GLITCH_DAYS.read_text())
    bad = {}
    for lane, ranges in record["bad"].items():
        bad[lane] = np.zeros(record["count"], bool)
        for first, last in ranges:
            bad[lane][first : last + 1] = True
    excess = {lane: np.array(x, float) for lane, x in record["excess"].items()}
    return record["first_bkjd"], record["bin_days"], bad, excess


def measure(time, num, den, period, t0, tdur, exposure):
    """Every transit the search used: its centre, numerator, denominator, coverage and Chases."""
    with np.errstate(divide="ignore", invalid="ignore"):
        size = np.abs(np.where(den > 0, num / np.sqrt(den), np.nan))
    half, span = 0.5 * exposure, SPAN * period
    first = int(np.ceil((time[0] - half - t0) / period))
    last = int(np.floor((time[-1] + half - t0) / period))
    rows = []
    for k in range(first, last + 1):
        centre = t0 + k * period
        i = np.searchsorted(time, centre - half)
        if i >= len(time) or not time[i] < centre + half or not den[i] > 0:
            continue
        covered = np.searchsorted(time, centre + tdur, "right") - np.searchsorted(
            time, centre - tdur
        )
        chases = 1.0
        if span > NEAR * tdur:
            lo, hi = (
                np.searchsorted(time, centre - span),
                np.searchsorted(time, centre + span, "right"),
            )
            gap = np.abs(time[lo:hi] - centre)
            rival = gap[(gap > NEAR * tdur) & (size[lo:hi] > FEATURE * size[i])]
            chases = min(rival.min(), span) / span if len(rival) else 1.0
        coverage = covered / max(2.0 * tdur / exposure, 1.0)
        rows.append((centre, num[i], den[i], coverage, chases))
    names = ("centre", "num", "den", "coverage", "chases")
    return {n: np.array([r[j] for r in rows], float) for j, n in enumerate(names)}


def on_glitches(centres, tdur, lane):
    """Whether each transit is dropped, and the largest excess of detections in its bins."""
    start, width, bad, excess = glitch_days()
    bad, excess = bad[lane], excess[lane]
    centres = np.asarray(centres, float)
    edge = [
        np.clip(np.floor((centres + s * tdur / 2 - start) / width).astype(np.int64), 0, len(bad) - 1)
        for s in (-1, 1)
    ]  # fmt: skip
    dropped = [bad[a : b + 1].mean() >= BAD_SHARE for a, b in zip(*edge)]
    return np.array(dropped, bool), np.array(
        [excess[a : b + 1].max() for a, b in zip(*edge)], float
    )


def gate_metrics(transits, dropped, excess):
    """What the gate's score reads, from a signal's transits."""
    num, den = transits["num"], transits["den"]
    good = ~dropped
    out = dict.fromkeys(NAMES) | {"transits": len(num), "transits_good": 0}
    if not good.any():
        return out
    ses = num / np.sqrt(den)
    power = np.maximum(ses, 0.0) ** 2
    top, bottom = np.sum(num[good]), np.sum(den[good])
    mes = top / np.sqrt(bottom)
    whole = np.sum(num) / np.sqrt(np.sum(den))
    out |= {
        "transits_good": int(np.sum(good & (transits["coverage"] >= 0.5))),
        "transits_mes": float(mes),
        "transits_share_left": float(mes / whole),
        "transits_brightening": float(np.mean(ses[good] < 0)),
        "transits_chases": float(np.mean(transits["chases"][good])),
        "transits_glitch_excess": float(np.sum(power * excess) / max(np.sum(power), 1e-9)),
    }  # fmt: skip
    if good.sum() > 1:
        strongest = np.flatnonzero(good)[np.argmax(ses[good])]
        rest, left = top - num[strongest], bottom - den[strongest]
        out["transits_rest_ratio"] = float(
            rest / np.sqrt(left) / (mes * np.sqrt(left / bottom))
        )
    return out


def signal_metrics(vetter, index, previous, clock, lane):
    """The gate's metrics of the vetter's signal at the detector's clock, earlier signals masked."""
    period, t0, tdur = clock
    dump = vetter.dump
    mask = dump.lc.mask & previous
    dump.Calculate_SES_by_Segment(mask=mask, tdurs=[tdur])
    transits = measure(
        dump.lc.time[mask], np.asarray(dump.num[0], float), np.asarray(dump.den[0], float),
        period, t0, tdur, vetter.exptime,
    )  # fmt: skip
    found = gate_metrics(transits, *on_glitches(transits["centre"], tdur, lane))
    return found | {"transits_search_mes": float(vetter.tces[index, 2])}
