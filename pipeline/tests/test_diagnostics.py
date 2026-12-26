"""Eclipse timing is a diagnostic on individual events across photometric products."""

import pandas as pd
import pytest

from calibration.diagnostics import review, survey


def example():
    row = {
        "source_id": 41,
        "lane": "psf_flat",
        "signal_id": "41:02",
        "det_period": 2.0,
        "det_tdur": 0.1,
        "det_mes": 9.0,
        "m_depth_ppt": 360.0,
        "m_transits_good": 3,
    }
    rejected = {
        **row,
        "lane": "sap_flat",
        "signal_id": "41:01",
        "det_period": 4.0,
        "det_t0": 16.0,
        "det_mes": 24.0,
        "det_tdur": 0.2,
        "m_depth_ppt": 70.0,
        "rules_fired": "score;binary_occultation_albedo",
    }
    events = pd.DataFrame(
        {
            "source_id": 41,
            "lane": "psf_flat",
            "signal_id": "41:02",
            "centre": [10.0, 12.0, 14.08, 16.3, 18.4],
            "glitch": [False, False, False, True, False],
            "coverage": [0.5, 1, 1, 1, 0.49],
        }
    )
    return pd.DataFrame([row]), pd.DataFrame([rejected]), events


def test_cross_product_timing_and_phase_counts(tmp_path):
    p, d, e = example()
    p.to_parquet(tmp_path / "passed.parquet")
    (tmp_path / "dismissed").mkdir()
    d.to_parquet(tmp_path / "dismissed/part.parquet")
    e.drop(columns="source_id").to_parquet(tmp_path / "transits.parquet")
    result = survey(tmp_path).iloc[0]
    assert result.flag_eclipse_alias and not result.flag_deep_fit
    assert (result.eclipse_lane, result.eclipse_signal_id) == ("sap_flat", "41:01")
    assert result.eclipse_ratio == 0.5
    assert (result.eclipse_primary, result.eclipse_alternate) == (1, 2)
    assert result.eclipse_max_delta_days == pytest.approx(0.08)
    assert result.eclipse_limit_days == pytest.approx(0.1)


@pytest.mark.parametrize(
    "change",
    [
        {"rules_fired": "score;depth_ppt"},
        {"m_depth_ppt": 30.0},
        {"det_period": 2.0},  # same period
        {"det_period": 4.03},  # outside tolerance
        {"det_mes": 9.0},  # tie
        {"source_id": 42},
        {"det_t0": 16.5},
    ],
)
def test_period_match_alone_is_insufficient(change):
    p, d, e = example()
    result = review(p.assign(m_depth_ppt=361), d.assign(**change), e).iloc[0]
    assert result.flag_deep_fit and not result.flag_eclipse_alias
    assert pd.isna(result.eclipse_signal_id)


def test_all_usable_events_required_and_missing_data_is_an_error():
    p, d, e = example()
    e.loc[2, "centre"] = 14.15
    assert not review(p, d, e).flag_eclipse_alias.item()
    with pytest.raises(ValueError, match="Incomplete transit evidence"):
        review(p, d, e.iloc[:2])


def test_select_strongest_matching_binary_only():
    p, d, e = example()
    stronger = d.assign(det_mes=40, signal_id="41:03")
    strongest = d.assign(det_mes=80, signal_id="41:04", det_t0=16.5)
    assert (
        review(p, pd.concat([d, strongest, stronger]), e).eclipse_signal_id.item()
        == "41:03"
    )


def test_repeated_calibration_source_does_not_mix_injections():
    p, d, e = example()
    p = pd.concat([p.assign(case_id=case) for case in ["test-1", "test-2"]])
    result = review(
        p, d.assign(case_id="test-2"), e.assign(case_id="test-2"), group="case_id"
    )
    assert result.flag_eclipse_alias.tolist() == [False, True]
