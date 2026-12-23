"""The transit gate (glitch days, a signal carried by one transit, brightenings), second eclipse and shape gate."""

import numpy as np
import pytest

from vetter.policy import (
    POLICIES,
    SHAPE_SCORE,
    TRANSIT_SCORES,
    assess,
    binary_pieces,
    shape_pieces,
    transit_pieces,
    transit_ramp,
)
from vetter.single_transits import gate_metrics, glitch_days, measure, on_glitches

LANES = ("psf_flat", "sap_flat")


def transits(ses):
    ses = np.array(ses, float)
    ones = np.ones(len(ses))
    return {"num": ses, "den": ones, "coverage": ones, "chases": ones}


def dismissed(ses, lane, glitch=(), noise=1.0):
    ses = np.array(ses, float)
    dropped = np.zeros(len(ses), bool)
    dropped[list(glitch)] = True
    metrics = gate_metrics(transits(ses), dropped, np.where(dropped, 3.0, 0.0))
    return bool(transit_pieces(metrics | {"mad_sec_mes": noise}, TRANSIT_SCORES, lane))


@pytest.mark.parametrize("lane", LANES)
def test_equal_transits_pass(lane):
    assert not dismissed([4.0] * 6, lane)
    assert not dismissed([1.5] * 60, lane)


@pytest.mark.parametrize("lane", LANES)
def test_one_transit_or_a_glitch_cannot_carry_a_signal(lane):
    assert dismissed([12.0, 0.5, 0.5, -0.5], lane)
    assert dismissed([12.0, 0.5, 0.5, -0.5], lane, glitch=[0])
    assert dismissed([9.0, 9.0, 9.0], lane, glitch=[0, 1])


@pytest.mark.parametrize("lane", LANES)
def test_every_feature_counts_one_way(lane):
    against = {"glitch_excess", "brightening", "log_noise_mad"}
    for side in ("few", "many"):
        for name, weight in TRANSIT_SCORES[lane][side].items():
            if name != "intercept":
                assert weight <= 0 if name in against else weight >= 0


def test_the_metrics_rebuild_the_mes_without_its_glitches():
    ses = np.array([3.0, 4.0, 5.0, 20.0])
    metrics = gate_metrics(transits(ses), np.array([False] * 3 + [True]), np.zeros(4))
    assert metrics["transits"] == 4 and metrics["transits_good"] == 3
    assert metrics["transits_mes"] == pytest.approx(12.0 / np.sqrt(3))
    assert metrics["transits_share_left"] == pytest.approx(
        12.0 / np.sqrt(3) / (32.0 / 2)
    )
    assert metrics["transits_rest_ratio"] == pytest.approx((7.0 / 2) / (12.0 / 3))


def test_transits_are_read_at_their_nearest_cadence():
    exposure = 0.02
    time = np.arange(0.0, 40.0, exposure)
    num = np.zeros(len(time))
    centres = 3.0 + 10.0 * np.arange(4)
    num[np.round(centres / exposure).astype(int)] = [5.0, 6.0, 7.0, 8.0]
    gap = np.abs(time - 23.0) > 0.5
    found = measure(time[gap], num[gap], np.ones(gap.sum()), 10.0, 3.0, 0.2, exposure)
    assert found["num"].tolist() == [5.0, 6.0, 8.0]
    assert np.all(found["chases"] == 1.0)


def test_glitch_days_are_each_lanes_own():
    start, width, bad, _ = glitch_days()
    only_sap = np.flatnonzero(bad["sap_flat"] & ~bad["psf_flat"])
    centre = [start + (only_sap[0] + 0.5) * width]
    assert on_glitches(centre, 0.5 * width, "sap_flat")[0].all()
    assert not on_glitches(centre, 0.5 * width, "psf_flat")[0].any()


def test_unmeasured_transits_never_dismiss():
    assert transit_ramp(5) == 0.0 and transit_ramp(30) == 1.0
    for lane in LANES:
        assert transit_pieces({}, TRANSIT_SCORES, lane) == []
        assert assess({}, "linear-score-binary-transit-shape-gates", lane)["state"] == "KEPT"  # fmt: skip


def shape_fires(depth_ppt, impact, mes):
    metrics = {"depth_ppt": depth_ppt, "b": impact, "transits_search_mes": mes}
    return bool(shape_pieces(metrics, SHAPE_SCORE))


def test_deep_grazing_eclipses_are_dismissed_and_planets_are_not():
    assert shape_fires(250.0, 0.9, 60.0)
    assert not shape_fires(10.0, 0.3, 60.0)
    assert not shape_fires(0.5, 0.9, 12.0)
    assert not shape_pieces({"depth_ppt": 250.0, "b": 0.9}, SHAPE_SCORE)


def test_the_shape_counts_more_in_strong_signals():
    assert shape_fires(60.0, 0.95, 80.0) and not shape_fires(60.0, 0.95, 8.0)


def test_a_second_eclipse_alone_dismisses_only_with_every_gate():
    metrics = {
        "binary_secondary_mes": 20.0, "binary_secondary_noise": 1.0, "binary_next_dip_mes": 2.0,
        "binary_brightening_mes": 2.0, "binary_secondary_event_sigma": 8.0, "binary_secondary_halves_sigma": 5.0,
        "binary_secondary_is_own_transit": False, "binary_secondary_is_half_period": False,
        "binary_occultation_albedo": 40.0,
    }  # fmt: skip
    sealed = POLICIES["linear-score-binary-gate"]["binary_gate"]
    every = POLICIES["linear-score-binary-transit-shape-gates"]["binary_gate"]
    assert binary_pieces(metrics, sealed)[0] and not binary_pieces(metrics, sealed)[1]
    assert binary_pieces(metrics, every)[1]
    assert not binary_pieces(metrics | {"binary_occultation_albedo": 0.3}, every)[1]
