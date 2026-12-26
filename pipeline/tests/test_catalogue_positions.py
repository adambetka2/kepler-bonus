"""Regression cases for the product merge, attribution controls and paper tables."""

import pandas as pd
import pytest

from calibration import localization as loc
from calibration import localization_export as publish
from calibration import paper


def test_product_merge_respects_epoch_and_attributes_only_on_star(tmp_path):
    a = dict(
        source_id=42,
        period=10.0,
        t0=0.05,
        tdur=0.2,
        lane="psf_flat",
        mes=12.0,
        localization="ON_STAR",
        pixel_snr_at_star=6.0,
        boi_id="BOI-42-1",
        signal_id="42:01",
    )
    b = a | dict(lane="sap_flat", t0=5.0, pixel_snr_at_star=10.0)
    c = b | dict(t0=9.95, signal_id="42:02", boi_id="BOI-42-2", localization="NOT_SEEN")
    rows = pd.DataFrame([a, b, c])
    entries, chosen = loc.merged(rows)
    assert entries == [
        (0, "psf_flat+sap_flat", "BOI-42-1 BOI-42-2"),
        (1, "sap_flat", "BOI-42-1"),
    ]
    assert chosen == {0, 1, 2}
    bois = rows.iloc[[0, 1]].assign(
        boi_id=["BOI-42-1", "BOI-42-3"],
        lanes=[e[1] for e in entries],
        boi_ids=[e[2] for e in entries],
    )
    members = publish.members(bois, rows.assign(boi=True))
    assert members.flag_sap_position.sum() == 1
    assert members.boi_id.nunique() == 2
    v3 = tmp_path / "v3"
    v3.mkdir()
    members.to_parquet(v3 / "boi-members.parquet")
    passed = rows.assign(det_period=10.0, det_mes=12.0, m_depth_ppt=[2, 10, 7])
    passed.to_parquet(v3 / "passed.parquet")
    pd.DataFrame([dict(source_id=42, lane="sap_flat", star_share="1:0.5")]).to_parquet(
        v3 / "curves.parquet"
    )
    assert paper.depths(tmp_path).empty
    passed.loc[2, "localization"] = "ON_STAR"
    passed.to_parquet(v3 / "passed.parquet")
    paired = paper.depths(tmp_path)
    assert paired.boi_id.tolist() == ["BOI-42-1"]
    assert paired.depth_ppt_sap.tolist() == [7]
    with pytest.raises(ValueError):
        publish.members(bois, rows.assign(boi=[True, True, False]))


def test_existing_names_survive_representative_change(monkeypatch, tmp_path):
    from calibration import transit_gate

    monkeypatch.setattr(loc, "CATALOGUE", tmp_path)
    monkeypatch.setattr(
        transit_gate,
        "survey_rows",
        lambda *a: iter(
            [{"case_id": "sap_flat:42", "signals": [{"signal_id": "42:05"}]}]
        ),
    )
    old = pd.DataFrame(
        [
            ["psf_flat+sap_flat", "BOI-42-2 BOI-42-1", "BOI-42-1"],
            ["sap_flat", "BOI-42-3", "BOI-42-3"],
        ],
        columns=["lanes", "boi_ids", "boi_id"],
    )
    old.to_csv(tmp_path / "bois.csv", index=False)
    new = old.assign(
        source_id="42",
        boi_id=["BOI-42-2", "BOI-42-3"],
        lanes=["psf_flat+sap_flat", "psf_flat"],
    )
    assert loc.own_names(new).boi_id.tolist() == ["BOI-42-1", "BOI-42-6"]


def test_neighbour_control_requires_distinct_gaia_ids(tmp_path):
    v3 = tmp_path / "v3"
    v3.mkdir()
    star = 2053162287835259136
    row = dict(
        source_id=star,
        host_source_id=str(star),
        pixel_snr=5.0,
        host_separation_arcsec=1.0,
        disposition="CONFIRMED",
        host_localization="ON_STAR",
        offset_east_arcsec=1.0,
        offset_north_arcsec=0.0,
        host_east_arcsec=1.0,
        host_north_arcsec=0.0,
    )
    pd.DataFrame(
        [row, row | dict(host_source_id=str(star + 1)), row | dict(host_source_id=None)]
    ).to_parquet(v3 / "contamination.parquet")
    assert paper.kois(tmp_path).host_source_id.tolist() == [str(star + 1)]


def test_bootstrap_resamples_whole_apertures():
    centre, lo, hi = paper.bootstrap([1, 1, 2, 2], [0, 1, 1, 0], 1)
    assert centre == lo == hi == 0.5


def test_remeasurement_replaces_all_previous_trials_for_parent(monkeypatch, tmp_path):
    import os

    monkeypatch.setattr(loc, "OUT", tmp_path)
    for n, parents, values in (
        (1, "[1,2]", [(1, "a", 7), (1, "a", 12), (2, "b", 8)]),
        (2, "[1]", [(1, "a", 9)]),
    ):
        manifest = tmp_path / f"files-{n}.json"
        manifest.write_text(parents)
        os.utime(manifest, (n, n))
        pd.DataFrame(values, columns=["parent", "signal_id", "want"]).to_parquet(
            tmp_path / f"trials-{n}.parquet"
        )
    latest = loc.latest_batches(tmp_path)
    assert sorted(loc.measurements(tmp_path, latest, "trials").want) == [8, 9]
    (tmp_path / "maps").mkdir()
    (tmp_path / "maps/1.pickle").touch()
    with pytest.raises(ValueError, match="changed since localization"):
        loc.latest_batches(tmp_path)


def test_aperture_guard_catches_prior_hosts_and_cross_product_overlap():
    data = pd.DataFrame(
        [
            ("psf_flat", "kic42", "development", False),
            ("sap_flat", "42", "holdout", False),
            ("sap_flat", "17", "holdout", True),
            ("psf_flat", "kic17", "holdout", False),
            ("sap_flat", "142", "holdout", False),
        ],
        columns=["lane", "parent_tpf", "partition", "prior_sap"],
    )
    assert paper.held_out_apertures(data).index.tolist() == [4]


def test_release_rejects_ties_and_changed_ephemerides():
    shared = dict(lane="psf_flat", source_id=42, signal_id="42:01")
    passed = pd.DataFrame(
        [
            dict(
                **shared,
                det_period=4.0,
                det_t0=0.1,
                det_tdur=0.2,
                det_mes=9.0,
                localization="ON_STAR",
                pixel_snr=5.0,
                pixel_snr_at_star=4.0,
                offset_chi2=9.0,
                star_share_of_probability=0.51,
                boi=True,
            )
        ]
    )
    boi = pd.DataFrame(
        [
            dict(
                **shared,
                period=4.0,
                t0=0.1,
                tdur=0.2,
                mes=9.0,
                boi_id="BOI-42-1",
                lanes="psf_flat",
                boi_ids="BOI-42-1",
            )
        ]
    )
    assert len(publish.check_positions(passed, boi)) == 1
    with pytest.raises(ValueError, match="Invalid source attribution"):
        publish.check_positions(passed.assign(star_share_of_probability=0.5), boi)
    with pytest.raises(AssertionError):
        publish.check_positions(passed, boi.assign(t0=2.1))
