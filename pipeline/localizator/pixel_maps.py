"""A signal's transit depth in every pixel of a target pixel file, and the same measurement where nothing transits.

One linear regression per pixel and quarter: every signal of the source, each signal's clock again at a few nearby
phases without a transit, and the quarter's trends (upstream's splines and polynomials). The maps at the empty phases
are what the pixels' noise, systematics of bright neighbours included, looks like through the same measurement.
"""

import numpy as np

from localizator import accelerated_model
from localizator.upstream.utils import create_polynomial_design_matrix

# Empty phases, in durations from the transit; a signal takes those its period has room for.
SHIFTS = (2.0, -2.0, 3.5, -3.5, 5.0, -5.0, 6.5, -6.5)
# The ingress and egress, each a fifth of the duration, or an exposure if that is longer.
RAMP = 0.2
# Pixels kept on each side of the source.
REACH = 10
MIN_CADENCES = 3
# Custom apertures, the open clusters' tiles most of all, have thousands of pixels: nearly every cadence is flagged for a
# cosmic ray somewhere. Theirs keep the flags the photometry keeps (config.json, retained_quality_bits).
CUSTOM, RETAINED = 100_000_000, 16 | 128 | 8192 | 131072 | 262144


def transit_shape(time, period, t0, tdur, exposure):
    """-1 in transit, 0 outside, linear across ingress and egress."""
    away = np.abs((time - t0 + 0.5 * period) % period - 0.5 * period)
    ramp = max(exposure, RAMP * tdur)
    return -np.clip((0.5 * tdur - away) / ramp + 0.5, 0.0, 1.0)


def clean(quality, parent):
    """The cadences of a target pixel file that are used."""
    return (np.asarray(quality) & ~(RETAINED if parent >= CUSTOM else 0)) == 0


def empty_phases(period, tdur):
    return [s for s in SHIFTS if (abs(s) + 1.5) * tdur < 0.5 * period]


def stamp(tpf, row, column):
    """(slices, keep): the pixels within REACH of the source."""
    height, width = tpf.flux.shape[1:]
    rows = slice(max(int(row) - REACH, 0), min(int(row) + REACH + 1, height))
    columns = slice(max(int(column) - REACH, 0), min(int(column) + REACH + 1, width))
    return rows, columns


def usable_cadences(tpf, allowed, flux, errors, signals):
    """The light curve's cadences with every pixel measured, outside the transits left out."""
    keep = allowed & np.isfinite(tpf.time)
    keep &= np.isfinite(flux).all(axis=1) & (errors > 0).all(axis=1)
    for _, _, tdur, left_out in signals:
        for centre in left_out:
            keep &= ~(np.abs(tpf.time - centre) < tdur)
    return keep


def clocks(time, signals, exposure):
    """The signals' transit shapes with enough cadences, each followed by its empty phases; (signal, phase) of each."""
    shapes, owners = [], []
    for i, (period, t0, tdur, _) in enumerate(signals):
        phases = [(None, 0.0), *enumerate(empty_phases(period, tdur))]
        for k, shift in phases:
            shape = transit_shape(time, period, t0 + shift * tdur, tdur, exposure)
            if np.sum(shape < -0.5) >= MIN_CADENCES:
                shapes.append(shape)
                owners.append((i, k))
            elif k is None:
                break
    return shapes, owners


def quarter_maps(tpf, allowed, signals, exposure, row, column):
    """{signal index: maps} of one quarter, and what its position fit needs; None without a usable transit.

    `signals` are (period, t0, tdur, times to leave out) in BKJD.
    """
    rows, columns = stamp(tpf, row, column)
    if rows.start >= rows.stop or columns.start >= columns.stop:
        return None
    flux, errors = tpf.flux[:, rows, columns], tpf.flux_err[:, rows, columns]
    good = np.nansum(np.abs(flux), axis=0) > 0
    keep = usable_cadences(tpf, allowed, flux[:, good], errors[:, good], signals)
    time, pix, pix_err = tpf.time[keep], flux[keep][:, good], errors[keep][:, good]
    if not good.any() or len(time) < 100:
        return None
    shapes, owners = clocks(time, signals, exposure)
    if not shapes:
        return None
    longest = max(signals[i][2] for i, _ in owners)
    trends = [
        create_polynomial_design_matrix(time),
        accelerated_model.spline_design_matrix(time, longest),
    ]
    depth, error = regression(
        np.column_stack(shapes), trends, pix.astype(float), pix_err.astype(float)
    )
    found = {}
    for j, (i, k) in enumerate(owners):
        if not np.isfinite(depth[:, j]).all():
            continue
        if k is None:
            found[i] = {"depth": depth[:, j].astype(np.float32), "error": error[:, j].astype(np.float32),
                        "empty": [], "cadences": int(np.sum(shapes[j] < -0.5))}  # fmt: skip
        elif i in found:
            found[i]["empty"].append(depth[:, j].astype(np.float32))
    if not found:
        return None
    for maps in found.values():
        maps["empty"] = np.array(maps["empty"], np.float32).reshape(-1, int(good.sum()))
    return {
        "quarter": tpf.quarter, "channel": int(tpf.headers[0]["channel"]), "good": good,
        "origin": (tpf.headers[1]["2CRV4P"] + rows.start, tpf.headers[1]["1CRV4P"] + columns.start),
        "corner": (rows.start, columns.start), "epoch": float(np.median(time)),
        "image": np.median(pix, axis=0).astype(np.float32), "signals": found,
    }  # fmt: skip


def regression(shapes, trends, pix, pix_err):
    """Every column's depth and error in every pixel; NaN for the columns the trends or the others explain."""
    n = shapes.shape[1]
    try:
        return accelerated_model.transit_depths(
            np.hstack([shapes, *trends]), n, pix, pix_err
        )
    except np.linalg.LinAlgError:
        depth, error = np.full((2, pix.shape[1], n), np.nan)
    for j in range(n):
        try:
            d, e = accelerated_model.transit_depths(
                np.hstack([shapes[:, [j]], *trends]), 1, pix, pix_err
            )
        except np.linalg.LinAlgError:
            continue
        depth[:, j], error[:, j] = d[:, 0], e[:, 0]
    return depth, error
