"""Reproduce the installed scores and calibration decisions from the released tables.

From the pipeline directory run
    python -m calibration.replay ../catalogue/v3/calibration
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from calibration import transit_gate as gate
from calibration import vetting_policy as vp
from calibration.scoring import policy_kept
from common import require
from vetter import policy

CASE = ["lane", "partition", "case_id"]
KEY = [*CASE, "signal_id"]
BUDGET = {"psf_flat": 0.05, "sap_flat": 0.08, "sap_flat_with_psf_flat": 0.03}


def check_first(lane, rows):
    """Refit the original first test, including its unchanged development scrambles."""
    planet = rows.label.isin(vp.PLANETS).to_numpy()
    used = (
        planet
        | (rows.label.isin(vp.NEGATIVES) & ~rows.kind.isin(vp.REPORT_ONLY)).to_numpy()
    )
    values = pd.concat(
        [vp.feature_frame(rows.iloc[i : i + 4096]) for i in range(0, len(rows), 4096)]
    )
    for name in (lane, policy.WITH_OTHER_LANE.get(lane)):
        if name is None:
            continue
        take = (
            used
            if name == lane
            else used & np.isfinite(values.cross_lane_ratio.to_numpy())
        )
        target = policy.lane_policy("linear-score", name)
        fitted = vp.fit(values[take], planet[take], target, BUDGET[name])
        for key in ("intercept", "cut"):
            require(round(fitted[key], 4) == target[key], f"{name} {key} mismatch")
        weights = {k: round(v, 4) for k, v in fitted["weights"].items()}
        require(weights == target["weights"], f"{name} weight mismatch")
        finite = np.isfinite(values.loc[take, list(weights)]).all(axis=1)
        print(name, int(take.sum()), "eligible,", int(finite.sum()), "finite")


def check_fits(root, detections):
    curves = pd.read_parquet(root / "curves.parquet", columns=[*CASE, "kind"])
    rows = (
        detections[detections.partition == "development"]
        .merge(curves, on=CASE, how="left", validate="m:1")
        .rename(columns={"origin": "label", "det_mes": "mes"})
    )
    omitted = pd.read_parquet(root / "unchanged.parquet")
    extra = pd.read_parquet(root / "fit-supplement.parquet")
    require(
        omitted.flux_sha256.eq(omitted.original_flux_sha256).all(),
        "Unequal flux digests",
    )
    require(curves.merge(omitted, on=CASE).empty, "Unchanged scramble in evaluation")
    require(
        len(extra.merge(omitted, on=CASE, validate="m:1")) == len(extra),
        "Unknown fitting supplement",
    )
    fit = pd.concat([rows, extra], ignore_index=True)
    require(fit.partition.eq("development").all(), "Holdout row in fitting sample")
    require(
        fit.kind.notna().all() and not fit.duplicated(KEY).any(), "Bad fitting roster"
    )
    training = {}
    for lane, group in fit.groupby("lane"):
        check_first(lane, group)
        # Later tests used the original roster with transit measurements,
        # including metric failures. Unchanged scrambles enter neither fit.
        measured = group[group.m_transits.notna()]
        training[lane] = measured.rename(
            columns={k: k[2:] for k in group if k.startswith("m_transits")}
        )
    require(
        gate.transit_scores(training) == policy.TRANSIT_SCORES, "Transit score mismatch"
    )
    require(gate.shape_score(training) == policy.SHAPE_SCORE, "Shape score mismatch")


def check_flags(detections, signals):
    """Replay the two- and five-test decisions and every signal pass flag."""
    flags = policy_kept(detections, (gate.SEALED, gate.GATES))
    first = detections.m_transits.notna() & detections.failed_components.isna()
    require(np.array_equal(flags[gate.SEALED], first), "First two tests differ")
    kept = detections.vetting_state.eq("KEPT")
    require(np.array_equal(flags[gate.GATES], kept), "Five tests differ")
    matches = signals.merge(
        detections[KEY].assign(kept=kept), on=KEY, how="left", validate="m:1"
    )
    require(
        matches.kept[matches.recovered].notna().all(), "Missing recovered detection"
    )
    require(
        matches.passed.eq(matches.recovered & matches.kept.eq(True)).all(),
        "Signal pass flags differ",
    )
    print(
        int(kept.sum()),
        "kept of",
        len(detections),
        "detections,",
        len(signals),
        "truth signals",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("calibration", type=Path)
    root = parser.parse_args().calibration
    detections = pd.read_parquet(root / "detections.parquet")
    check_fits(root, detections)
    check_flags(detections, pd.read_parquet(root / "signals.parquet"))


if __name__ == "__main__":
    main()
