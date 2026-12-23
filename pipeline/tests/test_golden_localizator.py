"""The localizer: a planet's host in real pixels, and stars whose place is known."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from conftest import kic12644822

from common import read, receipt, write
from localizator import accelerated_model, gaia_field, pixel_maps, position
from localizator.program import run as localize


def localized(tmp_path, config, monkeypatch, disposition=None):
    target = kic12644822(tmp_path, monkeypatch)
    clock = target.record["clock"]
    vetting = tmp_path / "vetting"
    metrics = {k: clock[k] for k in ("period", "t0", "tdur")} | {"depth_ppt": 5.0}
    write(vetting / "vetting.json", {
        "source_id": target.record["packet"]["source_id"],
        "detections": receipt(target.detections / "detections.json"),
        "results": [{"signal_id": clock["signal_id"], "metrics": metrics}],
    })  # fmt: skip
    out = tmp_path / "localization"
    out.mkdir()
    return target, localize(
        SimpleNamespace(prepared=target.prepared, detections=target.detections,
                        vetting=vetting, request=target.request, out=out),
        config,
    )  # fmt: skip


def test_a_planets_light_comes_from_its_host(tmp_path, config, monkeypatch):
    target, result = localized(tmp_path, config, monkeypatch)
    (row,) = result["results"]
    assert result["state"] == "MEASURED" and row["verdict"] == "ON_STAR"
    assert row["offset"]["distance_degrees"] * 3600 < 0.5
    assert row["share"] > 0.99 and row["star_snr"] > 20
    # The fit upstream reached on 27 October lies within a few tenths of an arcsecond.
    native = target.record["native_localization_20261027"]["metrics"]
    assert abs(row["metrics"]["centerdec"] - native["centerdec"]) * 3600 < 0.5
    cos = np.cos(np.radians(native["centerdec"]))
    assert abs(row["metrics"]["centerra"] - native["centerra"]) * 3600 * cos < 0.5


class Gaussian:
    """A quarter of a synthetic star field: a round PRF in 4 arcsec pixels."""

    year, shift = 2011.0, np.zeros(2)

    def __init__(self, size=15):
        self.y, self.x = [
            4.0 * (v - size // 2) for v in np.mgrid[:size, :size].astype(float)
        ]

    def image(self, x, y):
        return (
            np.exp(-((self.x - x) ** 2 + (self.y - y) ** 2) / (2 * 3.0**2)) / 3.6
        ).ravel()


def sky(at, snr, quarters=6, seed=1):
    """The maps of a star at `at` losing light, with patterned noise as at the empty phases."""
    rng, responses, maps = np.random.default_rng(seed), [], []
    for _ in range(quarters):
        response = Gaussian()
        # A bright neighbour's residuals: the same pattern with another amplitude at every phase.
        pattern = np.gradient(response.image(12.0, -8.0)) * 40.0
        noise = rng.normal(size=(9, 225)) + rng.normal(size=(9, 1)) * pattern
        image = response.image(*at)
        depth = noise[0] + snr / np.sqrt(quarters) / np.linalg.norm(image) * image
        responses.append(response)
        maps.append({"depth": depth, "error": np.ones(225), "empty": noise[1:]})
    return position.Sky(responses, maps, (0.0, 0.0))


STARS = np.array(
    [
        [0.0, 0.0, 0.0, 0.0, 17.0],
        [6.0, 3.0, 0.0, 0.0, 17.5],
        [-14.0, 8.0, 0.0, 0.0, 15.0],
    ]
)


@pytest.mark.parametrize("seed", range(5))
def test_the_light_is_traced_to_the_star_that_loses_it(seed):
    found = position.locate(sky((0.0, 0.0), 20.0, seed=seed), STARS, 0)
    assert (
        position.verdict(found) == "ON_STAR" and np.hypot(found["x"], found["y"]) < 1.0
    )
    found = position.locate(sky((6.0, 3.0), 20.0, seed=seed), STARS, 0)
    assert position.verdict(found) == "ELSEWHERE" and found["share"] < 1e-6
    assert np.hypot(found["x"] - 6.0, found["y"] - 3.0) < 1.0


@pytest.mark.parametrize("seed", range(5))
def test_noise_with_a_pattern_is_not_a_signal(seed):
    assert (
        position.verdict(position.locate(sky((0.0, 0.0), 0.0, seed=seed), STARS, 0))
        != "ON_STAR"
    )


def test_a_depth_map_measures_transits_and_nothing_at_empty_phases():
    """A transit injected in one pixel of a noisy, drifting file."""
    rng = np.random.default_rng(3)
    time = 200.0 + 0.0204 * np.arange(4000)
    flux = 500.0 + rng.normal(size=(4000, 5, 5)) + 3.0 * np.sin(time / 7)[:, None, None]
    flux[:, 2, 2] += 4.0 * pixel_maps.transit_shape(time, 5.0, 202.0, 0.25, 0.0204)
    headers = [{"channel": 1}, {"1CRV4P": 100, "2CRV4P": 200}]
    tpf = SimpleNamespace(
        time=time, flux=flux, flux_err=np.ones_like(flux), headers=headers, quarter=2
    )
    maps = pixel_maps.quarter_maps(
        tpf, np.ones(4000, bool), [(5.0, 202.0, 0.25, [])], 0.0204, 2.0, 2.0
    )
    signal = maps["signals"][0]
    depth, error = signal["depth"].reshape(5, 5), signal["error"].reshape(5, 5)
    assert depth[2, 2] == pytest.approx(4.0, abs=4 * error[2, 2])
    others = np.delete(depth / error, 12)
    assert np.abs(others).max() < 5 and signal["empty"].shape == (8, 25)
    assert np.std(signal["empty"] / signal["error"]) == pytest.approx(1.0, abs=0.25)


def test_a_field_table_holds_the_archives_cone(fixtures, tmp_path):
    columns = gaia_field.votable_columns((fixtures / "gaia-sources.vot").read_bytes())
    ra, dec = float(np.median(columns["ra"])), float(np.median(columns["dec"]))
    gaia_field.save(
        tmp_path / "field", columns, (ra - 1, ra + 1), (dec - 1, dec + 1), []
    )
    field = gaia_field.Field.load(tmp_path / "field")
    stars, names = position.neighbours(ra, dec, field)
    distance = gaia_field.separation(ra, dec, columns["ra"], columns["dec"]) * 3600
    assert set(names) == set(columns["source_id"][distance <= position.REACH])
    assert np.hypot(stars[:, 0], stars[:, 1]).max() <= position.REACH * 1.001


def test_a_column_the_trends_explain_is_not_estimable():
    n = 400
    trend = np.vander(np.linspace(-1, 1, n), 3)
    with pytest.raises(accelerated_model.NotEstimable):
        accelerated_model.transit_depths(
            np.hstack([trend[:, :1], trend]), 1, np.ones((n, 2)), np.ones((n, 2))
        )


def test_the_record_is_written(tmp_path, config, monkeypatch):
    _, result = localized(tmp_path, config, monkeypatch)
    stored = read(tmp_path / "localization/localization.json")
    assert stored["results"][0]["verdict"] == result["results"][0]["verdict"]
    assert stored["decision_policy_applied"] is True


def row(index, lane, period, t0, mes, depth=2.0, verdict="ON_STAR"):
    return {"Index": index, "source_id": "1", "lane": lane, "boi_id": f"{lane}-{index}", "period": period, "t0": t0, "tdur": 0.1,
            "mes": mes, "depth_ppt": depth, "localization": verdict, "pixel_snr_at_star": mes}  # fmt: skip


def test_bois_are_one_row_per_signal():
    from calibration.localization import merged

    def bois(*rows):
        table = pd.DataFrame([row(i, *r) for i, r in enumerate(rows)]).set_index(
            "Index"
        )
        return merged(table)

    # One signal in both products, its periods within 0.1%; another planet beside it.
    entries, chosen = bois(
        ("psf_flat", 5.0, 130.0, 12.0),
        ("sap_flat", 5.004, 130.02, 11.0),
        ("sap_flat", 9.0, 131.0, 9.0),
    )
    assert [e[1] for e in entries] == ["psf_flat+sap_flat", "sap_flat"]
    assert chosen == {0, 1, 2}
    # Periods further apart are two signals.
    entries, _ = bois(("psf_flat", 5.0, 130.0, 12.0), ("sap_flat", 5.01, 130.02, 11.0))
    assert [e[1] for e in entries] == ["psf_flat", "sap_flat"]
    # Localized on the star in one product is enough, in none it is no BOI.
    assert bois(
        ("psf_flat", 5.0, 130.0, 12.0), ("sap_flat", 5.0, 130.0, 11.0, 2.0, "ELSEWHERE")
    )[0]
    assert not bois(("psf_flat", 5.0, 130.0, 12.0, 2.0, "ELSEWHERE"))[0]


def test_custom_apertures_keep_cadences_flagged_for_cosmic_rays():
    quality = np.array([0, 128, 8192 | 128, 32768, 4])
    assert pixel_maps.clean(quality, 8573780).tolist() == [
        True,
        False,
        False,
        False,
        False,
    ]
    assert pixel_maps.clean(quality, 100000940).tolist() == [
        True,
        True,
        True,
        False,
        False,
    ]
