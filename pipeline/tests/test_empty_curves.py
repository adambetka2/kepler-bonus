"""End-to-end: empty light curves (white noise, flat, sparse, no usable cadence) as both
calibration samples hold them: the pipeline finds nothing and fails on none."""

import json
import subprocess
from types import SimpleNamespace

import numpy as np
import pytest
from conftest import load_lane_host, packet

from calibration.empty_curves import KINDS, empty_arrays, empty_metadata, seed_of
from common import ROOT
from detector.program import run as detect
from vetter.program import run as vet

NATIVE = ROOT / "cuda/build/survey"
# What the search reports for each; white noise is searched and finds nothing.
UNSEARCHABLE = {"control_white": False, "control_flat": True, "control_sparse": True,
                "control_empty": True}  # fmt: skip
# Under 100 usable cadences neither lane builds a search: no template, no trial period.
TOO_FEW = "Fewer than 100 usable cadences"


def no_search(stage):
    return stage["unsearchable"] != TOO_FEW or (
        stage["period_trial_count"] == 0 and stage["duration_days"] == []
    )


def empty_packet(folder, kind):
    lane = load_lane_host()
    arrays = empty_arrays(
        lane.prepared, lane.metadata, kind, seed_of(kind, lane.host["source_id"])
    )
    metadata = empty_metadata(lane.metadata, arrays, kind, f"empty-{kind}", "lane-host")
    return packet(folder, arrays, metadata), arrays


@pytest.mark.parametrize("kind", KINDS)
def test_an_empty_curve_yields_no_candidate(tmp_path, config, kind):
    prepared, arrays = empty_packet(tmp_path / "prepared", kind)
    if kind == "control_white":
        assert (
            arrays["mask"].sum() > 10000
            and abs(np.median(arrays["flux"][arrays["mask"]]) - 1) < 1e-3
        )
    detections, vetting = tmp_path / "detections", tmp_path / "vetting"
    detections.mkdir()
    vetting.mkdir()
    found = detect(SimpleNamespace(prepared=prepared, out=detections), config)
    assert found["candidates"] == []
    assert bool(found["unsearchable"]) == UNSEARCHABLE[kind], found["unsearchable"]
    assert no_search(found), found
    result = vet(
        SimpleNamespace(prepared=prepared, detections=detections, out=vetting), config
    )
    assert result["results"] == []


@pytest.mark.skipif(not NATIVE.exists(), reason="native lane not built")
def test_the_native_lane_finds_nothing_in_empty_curves(tmp_path):
    manifest = tmp_path / "manifest.jsonl"
    with manifest.open("w") as stream:
        for kind in KINDS:
            prepared, _ = empty_packet(tmp_path / kind, kind)
            stream.write(
                json.dumps({"case_id": kind, "prepared": str(prepared)}) + "\n"
            )
    out, log = tmp_path / "out.jsonl", tmp_path / "log.json"
    run = subprocess.run(
        [str(NATIVE), "--data", str(ROOT / "cuda/data"), "--workers", "2", str(manifest), str(out), str(log)],
        capture_output=True, text=True,
    )  # fmt: skip
    assert run.returncode == 0, run.stderr
    rows = {r["case_id"]: r for r in map(json.loads, out.read_text().splitlines())}
    assert set(rows) == set(KINDS)
    for kind, row in rows.items():
        assert row["state"] == "COMPLETE", (kind, row.get("error"))
        detect_stage = row["stages"]["detect"]
        assert detect_stage["candidates"] == [], kind
        assert bool(detect_stage["unsearchable"]) == UNSEARCHABLE[kind], (
            kind,
            detect_stage["unsearchable"],
        )
        assert no_search(detect_stage), (kind, detect_stage)
