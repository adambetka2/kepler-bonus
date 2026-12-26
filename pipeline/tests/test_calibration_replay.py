"""Regression checks for held detections and registered calibration packet paths."""

import json
from pathlib import Path

import pandas as pd
import pytest

from calibration import paths, sample_builder, scoring, study, transit_gate
from common import digest, receipt, write


def test_metric_failure_and_missing_vetting_never_pass():
    row = scoring.candidate_row(
        {"case_id": "c", "kind": "control_original"},
        {"signal_id": "s", "period": 2, "mes": 12, "tdur": 0.1},
        ("unexplained", None, None),
        {},
        {},
    )
    candidates = pd.DataFrame(
        [
            row,
            {"metric_errors": "cosine_vs_transit"},
            {"failed_components": "cosine_vs_transit"},
            {"vetting_state": "UNRESOLVED"},
            {"vetting_state": "KEPT"},
        ]
    ).assign(lane="psf_flat")
    for flags in scoring.policy_kept(candidates).values():
        assert flags.tolist() == [False, False, False, False, True]


def test_nullable_binary_evidence_and_shape_strength():
    # A deep eclipse with corroborating ellipsoidal variation fails the binary gate.
    candidates = pd.DataFrame(
        {
            "m_binary_ellipsoidal_halves_agree": pd.array(
                [True, False], dtype="boolean"
            ),
            "m_binary_ellipsoidal_sigma": [8.0, 0.0],
            "m_binary_ellipsoidal_mass_ratio": [0.2, 0.0],
            "m_depth_ppt": [40.0, 80.0],
            "m_b": [0.5, 1.0],
            "m_transits": [None, 5],
            "det_mes": [9.0, 100.0],
        }
    )
    flags = scoring.policy_kept(candidates)
    assert flags[transit_gate.SEALED].tolist() == [False, True]
    assert flags[transit_gate.GATES].tolist() == [False, False]


def test_rebased_case_keeps_the_correct_product_and_counterpart(tmp_path):
    sample = tmp_path / "sap"
    sample.mkdir()
    rows = pd.DataFrame(
        {
            "case_id": ["a", "b", "c"],
            "prepared": [f"old/sap/light-curves/{k}" for k in "abc"],
            "truth": [f"old/sap/truth/{k}.json" for k in "abc"],
            "cross_lane": ["old/psf/light-curves/a", "old/sap/psf-flat/other", None],
        }
    )
    path = sample / "cases.parquet"
    rows.to_parquet(path, index=False)
    before = digest(path)
    rebased = paths.read_cases(sample)
    assert digest(path) == before
    assert Path(rebased.prepared[0]) == sample / "light-curves/a"
    assert Path(rebased.truth[0]) == sample / "truth/a.json"
    assert Path(rebased.cross_lane[0]) == tmp_path / "calibration-sample/light-curves/a"
    assert Path(rebased.cross_lane[1]) == sample / "psf-flat/other"
    assert pd.isna(rebased.cross_lane[2])
    with pytest.raises(ValueError, match="Packet and case differ"):
        paths.resolve_case(sample, {"case_id": "a", "prepared": "old/light-curves/b"})


def test_moved_study_verifies_bytes_without_rewriting_receipts(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "ROOT", tmp_path)
    sample = tmp_path / "data/sample"
    (sample / "manifests").mkdir(parents=True)
    job = {"case_id": "a", "prepared": "old/location/light-curves/a"}
    manifest = sample / "manifests/development-all.jsonl"
    manifest.write_text(json.dumps(job) + "\n")
    registry = tmp_path / "registry.json"
    write(
        registry,
        {
            "name": "sample",
            "root": "old/location",
            "records": {},
            "manifests": {
                "development-all": receipt(manifest) | {"path": "old/manifest"}
            },
        },
    )
    state = study.sample_state(registry)
    folder = tmp_path / "study"
    study.start(folder, {}, state, ["development"])
    assert json.loads(manifest.read_text()) == job
    assert json.loads((folder / "manifest.jsonl").read_text())["prepared"] == str(
        sample / "light-curves/a"
    )
    manifest.write_text("\n")
    with pytest.raises(ValueError, match="changed since registration"):
        study.sample_state(registry)


def test_moved_target_fits_requires_the_registered_hash(tmp_path, monkeypatch):
    monkeypatch.setattr(sample_builder, "KBONUS_FITS", tmp_path)
    path = tmp_path / "target.fits"
    path.write_bytes(b"sample")
    provenance = {"kbonus_fits": receipt(path) | {"path": "old/target.fits"}}
    assert sample_builder.registered_fits(provenance) == str(path)
    path.write_bytes(b"other")
    with pytest.raises(ValueError, match="FITS changed"):
        sample_builder.registered_fits(provenance)


def test_holdout_cannot_enter_the_historical_fit():
    with pytest.raises(ValueError, match="Only development"):
        transit_gate.kept_signals("psf_flat", "holdout", historical_fit=True)


def test_relocated_receipts_are_checked_as_a_whole(tmp_path, monkeypatch):
    registry = tmp_path / "sap.json"
    monkeypatch.setitem(study.REGISTRIES, "sap_flat", registry)
    a, b = tmp_path / "a", tmp_path / "b"
    for file in (a, b):
        file.write_text("before")
    write(
        registry,
        {
            "name": "sample",
            "root": str(tmp_path),
            "manifests": {},
            "records": {"a": receipt(a), "b": receipt(b)},
        },
    )
    for file in (a, b):
        file.write_text("after")
    moved = tmp_path / "sap-relocated.json"
    write(
        moved,
        {
            "registry_sha256": digest(registry),
            "replaced_sha256": {"a": digest(a), "b": digest(b)},
        },
    )
    assert study.sample_state(registry)["registry_sha256"] == digest(moved)
    a.write_text("before")
    with pytest.raises(ValueError, match="changed since registration"):
        study.sample_state(registry)
    b.write_text("before")
    assert study.sample_state(registry)["registry_sha256"] == digest(registry)
