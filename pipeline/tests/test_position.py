"""The bounded localization profile, independent of external pixel files."""

import math

import numpy as np
import pytest
from scipy.interpolate import RectBivariateSpline

from localizator import position, profile


def test_strict_verdict_boundaries():
    row = dict(best_snr=5, star_snr=5, share=0.5, behind=0.0)
    assert position.verdict(row) == "NEIGHBOUR"
    row["share"] = math.nextafter(0.5, 1)
    assert position.verdict(row) == "ON_STAR"
    row["behind"] = position.CONSISTENT
    assert position.verdict(row) == "ELSEWHERE"


def test_vanishing_prf_cannot_explain_a_large_loss():
    # An unbounded fit attributes the full power of this signal to a star
    # contributing just 1e-18 of its light to the stamp.
    assert profile.gain(1e-15, 1e-36, math.inf) == pytest.approx(1e6)
    assert profile.gain(1e-15, 1e-36, 1e5) < 1e-9
    assert profile.gain(-1, 1, 3) == 0
    assert profile.gain(4, 1, 3) == pytest.approx(15)
    assert profile.gain(1, 0, 3) == 0


def test_a_strong_offset_cannot_get_zero_cost_from_a_coarse_peak():
    # The free maximum lies between grid points. A displaced stellar model
    # can beat a coarse free fit by much more than the astrometric penalty.
    def terms(data, x, y, east, north):
        separation = (x - 0.8753) ** 2 + (y + 0.3162) ** 2
        return math.sqrt(1e8 * math.exp(-separation)), 1.0

    stars = np.zeros((1, 5))
    best, x, y, _, scores = profile.solve(
        terms, None, stars, np.array([2e4]), 0, 0.2, 48
    )
    assert (x, y) == pytest.approx((0.8753, -0.3162), abs=1e-6)
    assert best - scores[0] == pytest.approx((x * x + y * y) / 0.2**2, abs=1e-4)


def stamp(year):
    """A compact, masked cubic-spline model using the Response image path."""
    q = position.Response.__new__(position.Response)
    q.year = year
    q.rows = q.columns = np.arange(11, dtype=float)
    q.place = np.array([4.75, 4.5])
    q.shift = np.array([0.06, -0.02])
    q.scale = np.array([[0.10, 0.21], [-0.21, 0.10]])
    q.good = np.ones((11, 11), dtype=bool)
    q.good[0:4, 3] = False
    q.edge = 4.0
    q.unit = 0.25
    grid = np.linspace(-q.edge, q.edge, 65)
    a, b = np.meshgrid(grid, grid, indexing="ij")
    q.spline = RectBivariateSpline(grid, grid, np.exp(-a * a - 0.9 * b * b))
    return q


def test_native_matches_scipy_and_uses_the_moving_hosts_coordinates():
    stars = np.array([[0, 0, 0, 0, 15], [2, 3, 0.4, -0.2, 16]], float)
    x, y, east, north, _ = stars[1]
    responses = [stamp(y) for y in (2009, 2011, 2013)]
    rng = np.random.default_rng(42)
    maps = []
    for q in responses:
        dt = q.year - position.EPOCH
        depth = 1e3 * q.image(x + east * dt, y + north * dt)
        maps.append(
            dict(
                depth=depth,
                error=rng.uniform(1, 2, len(depth)),
                empty=rng.normal(size=(6, len(depth))),
            )
        )
    sky = position.Sky(responses, maps, (0, 0))
    data = profile.packed(sky)
    for a, b in rng.uniform(-25, 25, size=(50, 2)):
        direct = sky.quarters(a, b, (east, north)).sum(axis=0)
        assert profile._terms(data, a, b, east, north) == pytest.approx(
            direct, abs=1e-10
        )
    host = position.locate(sky, stars, 1)
    assert host["drop"] == pytest.approx(1e3)
    assert host["star_snr"] == pytest.approx(sky.snr(x, y, (east, north)))
    assert (host["peak_pmra"], host["peak_pmdec"]) == (east, north)
    assert 0 <= host["behind"] < 1e-7
    assert position.verdict(host) == "ON_STAR"
    other = position.locate(sky, stars, 0)
    assert other["behind"] > position.CONSISTENT
    assert other["rival_behind"] == pytest.approx(host["behind"], abs=1e-7)
    assert other["best_snr"] == pytest.approx(host["best_snr"])


def test_control_source_ids_and_shifts_are_preserved(monkeypatch, tmp_path):
    import pickle

    import pandas as pd

    from calibration import localization as loc

    stars = np.array([[0.5, 0, 0, 0, 15], [2, 0, 0, 0, 15]], float)
    ids = np.array([2073593619075851008, 2079988511825038848])
    key = "sap_flat", "example"
    target = pd.DataFrame(
        [
            dict(
                lane=key[0],
                signal_id=key[1],
                source_id=str(ids[0]),
                ra_deg=0.0,
                dec_deg=0.0,
                koi="K",
                depth_ppt=1.0,
                phot_g_mean_mag=15.0,
            )
        ]
    )
    monkeypatch.setattr(loc, "targets", lambda: target.set_index(["lane", "signal_id"]))
    monkeypatch.setattr(loc, "hosts", lambda: {"K": (2 / 3600.0, 0.0)})
    monkeypatch.setattr(loc, "field", lambda: None)
    monkeypatch.setattr(position, "neighbours", lambda *args: (stars, ids))
    response = stamp(2012.0)
    monkeypatch.setattr(position, "aligned", lambda *args: [response])
    monkeypatch.setattr(loc, "INJECTIONS", 0)
    depth = 1e3 * response.image(2.0, 0.0)
    empty = np.zeros((5, len(depth)))
    empty[0] = response.image(0.5, 0.0)
    maps = [dict(quarter=7, depth=depth, error=np.ones_like(depth), empty=empty)]
    path = tmp_path / "47.pickle"
    path.write_bytes(pickle.dumps({key: maps}))
    _, [record], _ = loc.one_file(path)
    assert record["host_source_id"] == str(ids[1])
    assert record["host_separation_arcsec"] == pytest.approx(1.5)
    assert record["host_verdict"] == "ON_STAR"
    assert record["shift_by_quarter"] == [
        dict(quarter=7, shift_pixels=np.hypot(*response.shift))
    ]
    assert record["nothing"][0] == pytest.approx(np.linalg.norm(empty[0]))


def test_full_disk_search_finds_an_unlisted_peak_beyond_25_arcsec():
    # The source and every known star start in one basin of attraction.
    # A distant, stronger mode requires an independent sky search.
    def terms(data, x, y, east, north):
        close = 9.0 * math.exp(-(x * x + y * y) / 8.0)
        distant = 12.0 * math.exp(-((x - 32.51) ** 2 + (y + 20.13) ** 2) / 3.0)
        return close + distant, 1.0

    stars = np.array([[0, 0, 0, 0, 14], [1, 0, 0, 0, 15]], float)
    best, x, y, _, scores = profile.solve(
        terms, None, stars, np.full(2, 20.0), 0, 0.2, 48.0
    )
    assert (x, y) == pytest.approx((32.51, -20.13), abs=1e-5)
    assert best == pytest.approx(144.0)
    assert best - scores[0] == pytest.approx(63.0)


def test_grid_keeps_distinct_modes_and_respects_the_disk():
    def terms(data, x, y, east, north):
        top = 100.0 if x > 40 and y > 40 else 0.0
        for center in (-20.0, 3.0, 41.0):
            top += math.exp(-((x - center) ** 2 + (y - 1.0) ** 2) / 8.0)
        return top, 1.0

    seeds = profile._grid(terms, None, 0.0, 0.0, 1e3, 48.0)
    assert np.all(np.linalg.norm(seeds, axis=1) <= 48.0)
    for center in (-20.0, 3.0, 41.0):
        assert np.min(np.linalg.norm(seeds - [center, 1.0], axis=1)) < 1.0
