"""Profile one dimming amplitude and an astrometric offset.

The Python and Numba paths use the same search. Numba only needs the stored
bicubic splines and a compact representation of the noise in each quarter.
"""

import numpy as np
from numba import config, njit
from numba.extending import register_jitable
from numba.typed import List


@register_jitable
def gain(top, bottom, limit):
    """Improvement in chi-square, for a flux deficit between zero and limit."""
    if top <= 0.0 or bottom <= 0.0:
        return 0.0
    drop = min(top / bottom, limit)
    return drop * (2 * top - drop * bottom)


@register_jitable
def _fit(evaluate, data, x, y, east, north, limit, x0, y0, penalty, reach, start=1.0):
    """Trust-region quadratic steps in the two coordinates, with direct-search fallback."""
    step = 0.2 if penalty else start
    best = gain(*evaluate(data, x, y, east, north), limit) - penalty * (
        (x - x0) ** 2 + (y - y0) ** 2
    )
    values = np.empty(8)
    for _ in range(80):
        # Central differences, with diagonal probes for the mixed derivative.
        xn, yn, trial = x, y, best
        for k in range(8):
            dx = (1, -1, 0, 0, 1, 1, -1, -1)[k]
            dy = (0, 0, 1, -1, 1, -1, 1, -1)[k]
            a, b = x + step * dx, y + step * dy
            g = gain(*evaluate(data, a, b, east, north), limit) - penalty * (
                (a - x0) ** 2 + (b - y0) ** 2
            )
            values[k] = g
            if g > trial and a * a + b * b <= reach * reach:
                xn, yn, trial = a, b, g
        xx = 2 * best - values[0] - values[1]
        yy = 2 * best - values[2] - values[3]
        xy = (values[5] + values[6] - values[4] - values[7]) / 4
        det = xx * yy - xy * xy
        if xx > 0 and yy > 0 and det > 0:
            gx, gy = (values[0] - values[1]) / 2, (values[2] - values[3]) / 2
            u, v = (yy * gx - xy * gy) / det, (xx * gy - xy * gx) / det
            scale = step / max(1.0, abs(u), abs(v))
            a, b = x + scale * u, y + scale * v
            g = gain(*evaluate(data, a, b, east, north), limit) - penalty * (
                (a - x0) ** 2 + (b - y0) ** 2
            )
            if g > trial and a * a + b * b <= reach * reach:
                xn, yn, trial = a, b, g
        if trial == best:
            if best == 0.0 and penalty and max(values) <= -penalty * step**2:
                break
            step *= 0.25
        elif max(abs(xn - x), abs(yn - y)) < 0.8 * step:
            step *= 0.25
        if step < 1e-5 or (step <= 0.001 and trial - best < 1e-7):
            best, x, y = trial, xn, yn
            break
        x, y, best = xn, yn, trial
    return best, x, y


@register_jitable
def _grid(evaluate, data, east, north, ceiling, reach):
    """Sample the full search disk on a 1.5 arcsec lattice at the searched source's motion."""
    step = 1.5
    side = int(reach / step)
    scores = np.zeros((2 * side + 1, 2 * side + 1))
    for j in range(len(scores)):
        for k in range(len(scores)):
            x, y = (j - side) * step, (k - side) * step
            if x * x + y * y <= reach * reach:
                scores[j, k] = gain(*evaluate(data, x, y, east, north), ceiling)
    # Refine the eight strongest local maxima, with no adjacent seeds.
    maxima = np.zeros_like(scores)
    for j in range(len(scores)):
        for k in range(len(scores)):
            value = scores[j, k]
            if value > 0.0 and value == np.max(
                scores[max(j - 1, 0) : j + 2, max(k - 1, 0) : k + 2]
            ):
                maxima[j, k] = value
    seeds = np.zeros((8, 2))
    n = 0
    for i in range(len(seeds)):
        row, col = divmod(np.argmax(maxima), len(maxima))
        if maxima[row, col] <= 0.0:
            break
        seeds[i, 0], seeds[i, 1] = (row - side) * step, (col - side) * step
        n += 1
        maxima[max(row - 1, 0) : row + 2, max(col - 1, 0) : col + 2] = 0.0
    return seeds[:n]


@register_jitable
def _mode(evaluate, data, stars, own, i, x, y, ceiling, reach, start=1.0):
    """Refine the mode at its seed motion and the motions of plausible nearby stars."""
    east, north = stars[i, 2:4]
    g, a, b = _fit(
        evaluate, data, x, y, east, north, ceiling, 0.0, 0.0, 0.0, reach, start
    )
    chosen = i
    u, v = a, b
    for k in range(len(stars)):
        if k == i:
            continue
        sx, sy, ex, ny = stars[k, :4]
        # Shift the starting point to preserve the sky location in mid-mission (2011).
        xx, yy = u + 5.0 * (ex - east), v + 5.0 * (ny - north)
        if xx * xx + yy * yy > reach * reach:
            continue
        if k != own and (sx - xx) ** 2 + (sy - yy) ** 2 > 4.0**2:
            continue
        other, c, d = _fit(
            evaluate, data, xx, yy, ex, ny, ceiling, 0.0, 0.0, 0.0, reach
        )
        if other > g:
            g, a, b, chosen = other, c, d, k
    return g, a, b, chosen


@register_jitable
def _patch(evaluate, data, east, north, ceiling, reach, x, y, best):
    """Sample bright modes more finely before descending to sub-grid scales."""
    value = gain(*evaluate(data, x, y, east, north), ceiling)
    a, b = x, y
    if value >= best * 0.5:
        for i in range(-10, 11):
            for j in range(-10, 11):
                u, v = x + 0.3 * i, y + 0.3 * j
                if u * u + v * v <= reach * reach:
                    g = gain(*evaluate(data, u, v, east, north), ceiling)
                    if g > value:
                        a, b, value = u, v, g
    return a, b


@register_jitable
def _start(evaluate, data, stars, own, initial, ceiling, reach):
    n = len(stars)
    best, bx, by, which = -1.0, 0.0, 0.0, own
    # Always start at the searched source and at each of the top three
    # fixed positions, skipping duplicates. They may have different motions.
    order = np.argsort(-initial)
    for j in range(-1, min(3, n)):
        i = own if j < 0 else order[j]
        if j >= 0 and i == own:
            continue
        x, y, east, north = stars[i, :4]
        g, a, b, k = _mode(evaluate, data, stars, own, i, x, y, ceiling, reach)
        if g > best:
            best, bx, by, which = g, a, b, k
    east, north = stars[own, 2:4]
    for x, y in _grid(evaluate, data, east, north, ceiling, reach):
        x, y = _patch(evaluate, data, east, north, ceiling, reach, x, y, best)
        g, a, b, k = _mode(evaluate, data, stars, own, own, x, y, ceiling, reach, 0.15)
        if g > best:
            best, bx, by, which = g, a, b, k
    return best, bx, by, which


@register_jitable
def solve(evaluate, data, stars, limits, own, floor, reach):
    """Approximate the maximum over position and the catalogued proper motions.

    Optimize a common nonnegative flux loss across all quarters. The free fit
    may use up to the brightest star's allowance. A stellar fit is limited by
    its own flux and pays a quadratic penalty for displacement. Each fitted
    star contributes an unpenalized trial so the free fit nests every stellar
    fit even when a local search finds a different peak.
    """
    n = len(stars)
    ceiling = np.max(limits)
    initial = np.empty(n)
    scores = np.empty(n)
    for i in range(n):
        x, y, east, north = stars[i, :4]
        top, bottom = evaluate(data, x, y, east, north)
        initial[i] = gain(top, bottom, ceiling)
        scores[i] = gain(top, bottom, limits[i])
    best, bx, by, which = _start(evaluate, data, stars, own, initial, ceiling, reach)
    penalty = 1.0 / (floor * floor)
    # A stellar fit includes the cost of shifting the coordinates. Its solution
    # is also a trial for the free sky, with the same proper motion and no cost.
    for i in range(n):
        x, y, east, north = stars[i, :4]
        value, a, b = _fit(
            evaluate, data, x, y, east, north, limits[i], x, y, penalty, reach
        )
        # Also try the current peak when its spatial penalty fits the
        # available gain (allowing one unit of chi-square for rounding).
        gap = penalty * ((x - bx) ** 2 + (y - by) ** 2)
        if gap > 1.0 and gap < best - scores[i] + 1.0:
            other, c, d = _fit(
                evaluate, data, bx, by, east, north, limits[i], x, y, penalty, reach
            )
            if other > value:
                value, a, b = other, c, d
        scores[i] = value
        free = gain(*evaluate(data, a, b, east, north), ceiling)
        if free > best:
            best, bx, by, which = free, a, b, i
        if initial[i] > best:
            best, bx, by, which = initial[i], x, y, i
    east, north = stars[which, 2:4]
    best, bx, by = _fit(
        evaluate, data, bx, by, east, north, ceiling, 0.0, 0.0, 0.0, reach
    )
    return best, bx, by, which, scores


@njit(cache=True)
def _basis(knots, point, weights):
    """Four active cubic B-spline basis functions (de Boor recurrence)."""
    i = np.searchsorted(knots, point, side="right") - 1
    weights[0] = 1.0
    for j in range(1, 4):
        carry = 0.0
        for r in range(j):
            lo = knots[i + 1 - j + r]
            hi = knots[i + 1 + r]
            scale = weights[r] / (hi - lo)
            weights[r] = carry + (hi - point) * scale
            carry = (point - lo) * scale
        weights[j] = carry
    return i - 3


@njit(cache=True, inline="always")
def _bicubic(coeff, ir, ic, wr, wc):
    """Apply the four nonzero row and column weights at one pixel."""
    v = 0.0
    for j in range(4):
        t = 0.0
        for k in range(4):
            t += wc[k] * coeff[ir + j, ic + k]
        v += wr[j] * t
    return v


@njit(cache=True)
def _terms(data, x, y, east, north):
    """PRF matched filter and squared norm. W² is diagonal minus low rank.

    The stored depths have already been whitened once. With the diagonal
    uncertainties folded into each PRF sample, the remaining operator is
    W = I - U.T @ diag(d) @ U for orthonormal rows U. Therefore the numerator
    uses W applied to the stored depths and the norm subtracts squared
    projections onto sqrt(d*(2-d))[:,None] * U.
    """
    top, bottom = 0.0, 0.0
    wr = np.empty(4)
    width, count = 0, 0
    for q in data:
        width = max(width, int(q[0][4]))
        count = max(count, len(q[-1]))
    wc = np.empty((width, 4))
    indices = np.empty(width, np.int64)
    projected = np.empty(count)
    for pos, scale, tx, ty, coeff, pixels, weight, linear, patterns in data:
        dt, edge, r0, c0, cols = pos
        dx, dy = x + east * dt, y + north * dt
        row = r0 + scale[0, 0] * dx + scale[0, 1] * dy
        col = c0 + scale[1, 0] * dx + scale[1, 1] * dy
        if (
            row < -edge
            or col < -edge
            or row > pixels[-1, 0] + edge
            or col > cols + edge
        ):
            continue
        indices.fill(-1)
        projected.fill(0.0)
        last = -1
        ir = 0
        norm = 0.0
        for p in range(len(pixels)):
            r, c = pixels[p, 0], pixels[p, 1]
            if abs(r - row) >= edge or abs(c - col) >= edge:
                continue
            if r != last:
                ir = _basis(tx, r - row, wr)
                last = r
            if indices[c] < 0:
                indices[c] = _basis(ty, c - col, wc[c])
            v = _bicubic(coeff, ir, indices[c], wr, wc[c]) * weight[p]
            top += v * linear[p]
            norm += v * v
            for j in range(len(patterns)):
                projected[j] += patterns[j, p] * v
        for p in projected:
            norm -= p * p
        bottom += norm
    return top, bottom


def supported(response):
    """The fast evaluator needs cubic knots spanning the PRF's active square."""
    if config.DISABLE_JIT or response.spline.degrees != (3, 3):
        return False
    tx, ty, _ = response.spline.tck
    return response.good.any() and response.edge <= min(-tx[3], tx[-4], -ty[3], ty[-4])


def packed(sky):
    """Convert each quarter once per fit, including injected depths."""
    data = List()
    for r, w, d in zip(sky.responses, sky.whiten, sky.depths, strict=True):
        tx, ty, coeff = r.spline.tck
        row, col = r.place + r.shift
        pos = np.array(
            [
                r.year - 2016.0,
                r.edge,
                row - r.rows[0],
                col - r.columns[0],
                len(r.columns),
            ]
        )
        if w.patterns is None:
            patterns = np.empty((0, len(d)))
            linear = d
        else:
            linear = d - (w.damping * (w.patterns @ d)) @ w.patterns
            patterns = np.sqrt(w.damping * (2.0 - w.damping))[:, None] * w.patterns
        data.append(
            (
                pos,
                r.scale,
                tx,
                ty,
                coeff.reshape(len(tx) - 4, len(ty) - 4),
                np.argwhere(r.good),
                r.unit / w.error,
                linear,
                patterns,
            )
        )
    return data


@njit
def native(data, stars, limits, own, floor, reach):
    return solve(_terms, data, stars, limits, own, floor, reach)
