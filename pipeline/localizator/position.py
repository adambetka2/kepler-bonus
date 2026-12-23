"""Where a signal's light comes from: the position at which one star explains its depth maps best.

A dimming star leaves the same image in every quarter, the pixel response function (PRF) at its position times one
flux drop. Its S/N at a position is the matched filter of that image in the depth maps, in the noise the maps show at
empty phases (localizator/pixel_maps.py). The S/N over the sky is largest at the source: the best position, its error,
and how much worse the light curve's own star or any Gaia neighbour explains the signal all follow from it.
"""

import math

import numpy as np

from localizator.cone_search import ArchiveUnreachable, archive_columns  # noqa: F401

ARCSEC = 3600.0
EPOCH = 2016.0  # Gaia DR3's
MAX_SHIFT = 0.5  # pixels a quarter's coordinates may move
FAINTER = 5.0  # magnitudes below the brightest star that still help to align a quarter
REACH = 48.0  # arcsec: Gaia stars considered
# Position error that remains in the brightest signals of known hosts, per axis (calibration/localization.py).
FLOOR = 0.2
# Chi-square by which a star may explain a signal worse than the best position: 3 sigma in two dimensions.
CONSISTENT = 11.83
# S/N a signal needs in the pixels, at its star and at its best position.
SEEN = 4.0
# The star must be the likeliest source of all the Gaia stars that can lose so much light.
LIKELIEST = 0.5
# Arcsec from the best position within which a star is also tried displaced by the coordinates' error.
CLOSE = 4.0


ZERO_FLUX = 1.74e5  # e/s of a 12th magnitude star in Kepler's band


def flux(magnitude):
    return ZERO_FLUX * 10 ** (-0.4 * (np.asarray(magnitude) - 12.0))


def neighbours(ra, dec, field=None):
    """(x, y, motion x, motion y, G) and the identifiers of the Gaia stars around a position, arcsec in 2016."""
    if field is not None and field.covers(ra, dec, REACH / ARCSEC):
        found = field.take(field.cone(ra, dec, REACH / ARCSEC))
    else:
        found = archive_columns(ra, dec, REACH)
    cos = math.cos(math.radians(dec))
    table = np.column_stack([
        (found["ra"] - ra) * ARCSEC * cos, (found["dec"] - dec) * ARCSEC,
        np.nan_to_num(found["pmra"]) / 1e3, np.nan_to_num(found["pmdec"]) / 1e3, found["phot_g_mean_mag"],
    ])  # fmt: skip
    keep = np.isfinite(table).all(axis=1)
    return table[keep], np.asarray(found["source_id"])[keep]


def nearest(stars):
    return int(np.hypot(stars[:, 0], stars[:, 1]).argmin())


def year(bkjd):
    return 2000.0 + (bkjd + 2454833.0 - 2451545.0) / 365.25


class Whitener:
    """A quarter's inverse noise: formal errors, their excess at empty phases, and those phases' own patterns."""

    def __init__(self, error, empty):
        self.error = np.asarray(error, float)
        empty = np.asarray(empty, float)
        n, self.patterns = len(empty), None
        if n < 2:
            return
        # A few maps say little about one pixel's noise: shrink it towards the quarter's.
        excess = np.mean((empty / self.error) ** 2, axis=0)
        typical = np.median(excess)
        self.error = self.error * np.sqrt(
            np.maximum((n * excess + 4 * typical) / (n + 4), 1.0)
        )
        _, scale, self.patterns = np.linalg.svd(
            empty / self.error / math.sqrt(n), full_matrices=False
        )
        self.damping = 1.0 - 1.0 / np.sqrt(1.0 + scale**2)

    def __call__(self, image):
        image = image / self.error
        if self.patterns is None:
            return image
        return image - (self.damping * (self.patterns @ image)) @ self.patterns


class Response:
    """The PRF at a star of one quarter, and the pixels its position falls on."""

    def __init__(self, maps, ra, dec):
        from astropy.io.fits import Header
        from astropy.wcs import WCS
        from lkprf import KeplerPRF
        from scipy.interpolate import RectBivariateSpline

        from localizator.accelerated_model import channel_prf

        self.year = year(maps["epoch"])
        wcs, cos = (
            WCS(Header.fromstring(maps["wcs"], sep="")),
            math.cos(math.radians(dec)),
        )
        steps = np.array(
            [[0.0, 0.0], [10.0, 0.0], [-10.0, 0.0], [0.0, 10.0], [0.0, -10.0]]
        )
        column, row = wcs.all_world2pix(
            ra + steps[:, 0] / ARCSEC / cos, dec + steps[:, 1] / ARCSEC, 0
        )
        at = np.stack([row, column]) - np.array(maps["corner"])[:, None]
        self.place = at[:, 0] + np.array(maps["origin"], float)
        self.scale = np.column_stack([at[:, 1] - at[:, 2], at[:, 3] - at[:, 4]]) / 20.0
        self.good = maps["good"]
        self.rows = maps["origin"][0] + np.arange(self.good.shape[0], dtype=float)
        self.columns = maps["origin"][1] + np.arange(self.good.shape[1], dtype=float)
        prf = channel_prf(KeplerPRF, maps["channel"])
        prf._prepare_supersamp_prf(targets=[tuple(self.place)], shape=self.good.shape)
        terms = prf.interpolate.terms
        first = terms[0][1]
        self.spline = RectBivariateSpline.__new__(RectBivariateSpline)
        knots = first.tck[:2]
        self.spline.tck = (
            *knots,
            sum(weight * spline.tck[2] for weight, spline in terms),
        )
        self.spline.degrees, self.spline.fp = first.degrees, 0.0
        self.edge = float(
            min(-prf.PRFrow[0], prf.PRFrow[-1], -prf.PRFcol[0], prf.PRFcol[-1])
        )
        # The samples of the PRF one pixel apart sum to one.
        grid = np.arange(math.floor(prf.PRFrow[0]), math.ceil(prf.PRFrow[-1]))
        r, c = self.place % 1.0
        self.unit = 1.0 / self.spline(grid - r, grid - c).sum()
        self.shift = np.zeros(2)

    def image(self, x, y):
        """The kept pixels of a star x arcsec east and y north of the light curve's."""
        row, column = self.place + self.shift + self.scale @ (x, y)
        r, c = self.rows - row, self.columns - column
        picture = np.zeros(self.good.shape)
        near_r, near_c = np.abs(r) < self.edge, np.abs(c) < self.edge
        if near_r.any() and near_c.any():
            picture[np.ix_(near_r, near_c)] = (
                self.spline(r[near_r], c[near_c]) * self.unit
            )
        return picture[self.good]

    def align(self, picture, stars):
        """Shift the pixel coordinates to where the Gaia stars reproduce the quarter's mean image best.

        `stars` are (x, y) at the quarter's epoch. Their fluxes and a flat background are free, and a pixel counts by
        its square root, so that the brightest do not decide alone.
        """
        from scipy.optimize import nnls

        picture = np.asarray(picture, float)
        weight = 1.0 / np.sqrt(
            np.maximum(picture, 0.0) + np.median(np.abs(picture)) + 1.0
        )
        flat = weight / np.linalg.norm(weight)

        def without_flat(values):
            values = values * weight
            return values - (flat @ values) * flat

        target = without_flat(picture)

        def misfit(shift):
            self.shift = np.array(shift)
            columns = [without_flat(self.image(x, y)) for x, y in stars]
            sizes = [np.linalg.norm(c) for c in columns]
            kept = [c / s for c, s in zip(columns, sizes, strict=True) if s > 1e-6]
            if not kept:
                return np.linalg.norm(target)
            try:
                return nnls(np.column_stack(kept), target)[1]
            except (RuntimeError, np.linalg.LinAlgError):
                return np.linalg.norm(target)

        at, step = (0.0, 0.0), 0.1
        best = misfit(at)
        while step > 0.006:
            around = [
                (at[0] + a * step, at[1] + b * step)
                for a, b in ((1, 0), (-1, 0), (0, 1), (0, -1))
            ]
            value, shift = min((misfit(s), s) for s in around)
            if value < best and max(abs(shift[0]), abs(shift[1])) <= MAX_SHIFT:
                best, at = value, shift
            else:
                step /= 2
        self.shift = np.array(at)


class Sky:
    """A signal's S/N over the sky around its star, from its quarters' depth maps."""

    def __init__(self, responses, maps, motion, depths=None, empties=None):
        self.responses, self.maps, self.motion = responses, maps, motion
        empties = [m["empty"] for m in maps] if empties is None else empties
        depths = [m["depth"] for m in maps] if depths is None else depths
        self.whiten = [
            Whitener(m["error"], e) for m, e in zip(maps, empties, strict=True)
        ]
        self.depths = [
            w(np.asarray(d, float)) for w, d in zip(self.whiten, depths, strict=True)
        ]

    def quarters(self, x, y, motion=None):
        """(matched filter, its variance) of each quarter, for a star at (x, y) in 2016."""
        east, north = self.motion if motion is None else motion
        terms = []
        for response, whiten, depth in zip(
            self.responses, self.whiten, self.depths, strict=True
        ):
            years = response.year - EPOCH
            model = whiten(response.image(x + east * years, y + north * years))
            terms.append((model @ depth, model @ model))
        return np.array(terms)

    def snr(self, x, y, motion=None):
        top, bottom = self.quarters(x, y, motion).sum(axis=0)
        return top / math.sqrt(bottom) if bottom > 0 else 0.0

    def gain(self, x, y):
        """The chi-square a star at the position explains; negative where it would have to brighten."""
        value = self.snr(x, y)
        return value * abs(value)

    def climb(self, x, y):
        """(gain, x, y) of the nearest maximum, by a pattern search."""
        best, step = self.gain(x, y), 1.0
        while step > 0.02:
            around = [
                (x + a * step, y + b * step)
                for a, b in ((1, 0), (-1, 0), (0, 1), (0, -1))
            ]
            value, at = max((self.gain(*p), p) for p in around)
            if value <= best:
                step /= 2
                continue
            if math.hypot(*at) > REACH:
                break
            best, (x, y) = value, at
        return best, x, y

    def covariance(self, x, y, best, step=0.1):
        """The position's covariance (arcsec squared) from the gain's curvature at its maximum; NaN without one."""
        f = self.gain
        xx = f(x + step, y) + f(x - step, y) - 2 * best
        yy = f(x, y + step) + f(x, y - step) - 2 * best
        xy = (
            f(x + step, y + step)
            - f(x + step, y - step)
            - f(x - step, y + step)
            + f(x - step, y - step)
        ) / 4
        curvature = -np.array([[xx, xy], [xy, yy]]) / step**2 / 2
        if not (curvature[0, 0] > 0 and np.linalg.det(curvature) > 0):
            return np.full((2, 2), np.nan)
        return np.linalg.inv(curvature)


def worse(sky, best, star, at):
    """Chi-square by which a star explains the signal worse than the best gain, at `at`.

    Coordinates and PRF are off by FLOOR per axis: a star near the best position may be displaced, at that cost.
    """
    x, y, motion = star[0], star[1], (star[2], star[3])

    def excess(dx, dy):
        snr = sky.snr(x + dx, y + dy, motion)
        return best - snr * abs(snr) + (dx * dx + dy * dy) / FLOOR**2

    value, (a, b), step = excess(0.0, 0.0), (0.0, 0.0), FLOOR
    if value <= 0.0 or math.hypot(x - at[0], y - at[1]) > CLOSE:
        return max(value, 0.0)
    while step > 0.02:
        around = [
            (a + i * step, b + j * step) for i, j in ((1, 0), (-1, 0), (0, 1), (0, -1))
        ]
        least, place = min((excess(*p), p) for p in around)
        if least < value:
            value, (a, b) = least, place
        else:
            step /= 2
    return max(value, 0.0)


def aligned(maps, ra, dec, stars):
    """Each quarter's response, its coordinates aligned to the Gaia stars (x, y, motion x, motion y, G)."""
    bright = stars[stars[:, 4] < min(stars[:, 4].min() + FAINTER, 19.0)]
    if not len(bright):
        bright = stars[np.argmin(stars[:, 4])][None]
    responses = []
    for m in maps:
        response = Response(m, ra, dec)
        years = response.year - EPOCH
        response.align(
            m["image"], [(s[0] + s[2] * years, s[1] + s[3] * years) for s in bright]
        )
        responses.append(response)
    return responses


def locate(sky, stars, own, limits=None):
    """The best position and how the light curve's star (row `own` of `stars`) and its neighbours compare with it.

    `limits`: each star's flux in the maps' units; a star cannot lose more light than it gives.
    """
    snr = np.array([sky.snr(s[0], s[1], (s[2], s[3])) for s in stars])
    starts = [(0.0, 0.0)] + [
        (stars[k][0], stars[k][1])
        for k in np.argsort(-snr)[:2]
        if k != own or math.hypot(*stars[k][:2]) > 1.0
    ]
    best, x, y = max(sky.climb(*p) for p in starts)
    covariance = sky.covariance(x, y, best)
    behind = np.array([worse(sky, best, s, (x, y)) for s in stars])
    terms = sky.quarters(0.0, 0.0, (stars[own][2], stars[own][3]))
    top, bottom = terms.sum(axis=0)
    drop, error = (
        (top / bottom, 1.0 / math.sqrt(bottom)) if bottom > 0 else (0.0, math.inf)
    )
    able = np.ones(len(stars), bool)
    if limits is not None:
        # The drop a neighbour would need, from its own matched filter.
        for k, s in enumerate(stars):
            t, b = sky.quarters(s[0], s[1], (s[2], s[3])).sum(axis=0)
            able[k] = b > 0 and t / b - 3.0 / math.sqrt(b) < limits[k]
        able[own] = True
    weight = np.where(able, np.exp(-0.5 * (behind - behind[able].min())), 0.0)
    rivals = [k for k in np.argsort(behind) if k != own and able[k]]
    used = terms[:, 1] > 0
    amplitude = terms[used, 0] / terms[used, 1]
    return {
        "x": x, "y": y, "best_snr": math.copysign(math.sqrt(abs(best)), best), "star_snr": float(snr[own]),
        "covariance": covariance, "behind": float(behind[own]), "share": float(weight[own] / weight.sum()),
        "drop": float(drop), "drop_error": float(error),
        "rival": int(rivals[0]) if rivals else None, "rival_behind": float(behind[rivals[0]]) if rivals else None,
        "quarters_chi2": float(np.sum((amplitude - drop) ** 2 * terms[used, 1])), "quarters": int(used.sum()),
    }  # fmt: skip


def verdict(found):
    """ON_STAR, NEIGHBOUR (a star too close to tell apart is as likely or likelier), ELSEWHERE, or NOT_SEEN."""
    if found["best_snr"] < SEEN:
        return "NOT_SEEN"
    if found["behind"] > CONSISTENT:
        return "ELSEWHERE"
    if found["star_snr"] < SEEN:
        return "NOT_SEEN"
    return "NEIGHBOUR" if found["share"] < LIKELIEST else "ON_STAR"
