"""Empty light curves in a built calibration sample (PSF Flat's or SAP Flat's): curves the
pipeline must find nothing in, and must handle.

- control_white: the host's own usable cadences, flux 1 plus white noise at each quarter's
  point scatter (no star, no systematics); detections are false alarms on Gaussian noise.
- control_flat: flux exactly 1 on the usable cadences (no scatter at all).
- control_sparse: white noise on the first 99 usable cadences only (the search needs 100).
- control_empty: no usable cadence.

Each is made from one control_original case's prepared packet. Masked cadences hold no flux
(NaN, excluded as nonfinite). `add` writes them into the sample (light-curves/, truth/,
cases.parquet, the manifests, empty-curves.json); `audit` rebuilds them from truth alone.
"""

import argparse
import json
import math
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from calibration import sample_builder as sb
from calibration.lane_census import robust_std
from calibration.paths import read_cases, resolve_case
from common import digest, load_packet, read, receipt, require, save_packet, write
from detector.gap_padding import MIN_SEARCH_CADENCES

KINDS = ("control_white", "control_flat", "control_sparse", "control_empty")
COUNTS = {
    "control_white": 200,
    "control_flat": 20,
    "control_sparse": 20,
    "control_empty": 20,
}
NONFINITE = 1


def empty_arrays(arrays, metadata, kind, seed):
    """`arrays` (a prepared packet) made into the empty curve `kind`."""
    require(kind in KINDS, f"Unknown empty curve {kind}")
    out = {name: value.copy() for name, value in arrays.items()}
    usable = np.asarray(arrays["mask"], bool)
    keep = usable.copy()
    if kind == "control_sparse":
        keep[:] = False
        keep[np.flatnonzero(usable)[: MIN_SEARCH_CADENCES - 1]] = True
    elif kind == "control_empty":
        keep[:] = False
    rng = np.random.default_rng(seed)
    for quarter, scale in sorted(
        metadata["normalization_by_quarter"].items(), key=lambda q: int(q[0])
    ):
        group = np.flatnonzero((arrays["quarter"] == int(quarter)) & keep)
        if not len(group):
            continue
        whole = (arrays["quarter"] == int(quarter)) & usable
        point = robust_std(np.diff(arrays["flux"][whole])) / math.sqrt(2)
        if kind == "control_flat":
            flux, error = np.ones(len(group)), arrays["error"][group]
        else:
            flux, error = (
                1.0 + rng.normal(0.0, point, len(group)),
                np.full(len(group), point),
            )
        out["flux"][group], out["error"][group] = flux, error
        out["native_flux"][group], out["native_error"][group] = (
            scale * flux,
            scale * error,
        )
    gone = ~keep
    for name in ("flux", "native_flux"):
        out[name] = np.where(gone, np.nan, out[name])
    out["exclusion_bits"] = np.where(
        gone & usable, arrays["exclusion_bits"] | NONFINITE, arrays["exclusion_bits"]
    ).astype(arrays["exclusion_bits"].dtype)
    out["mask"] = keep
    return out


def empty_metadata(metadata, arrays, kind, case_id, origin):
    good = arrays["mask"]
    time = arrays["time"][good]
    m = {k: v for k, v in metadata.items() if k != "arrays"}
    return m | {
        "case_id": case_id, "calibration_case": True,
        "calibration_empty": {"kind": kind, "from_case": origin},
        "usable_cadences": int(good.sum()),
        "baseline_days": float(np.ptp(time)) if len(time) else 0.0,
        "first_valid_bkjd": float(time.min()) if len(time) else None,
        "last_valid_bkjd": float(time.max()) if len(time) else None,
        "median_formal_error_ppm": float(np.median(arrays["error"][good]) * 1e6) if len(time) else None,
    }  # fmt: skip


def seed_of(kind, source_id):
    return int(sb.keyed("empty", kind, source_id)[:16], 16)


def lane_of(sample):
    plan = read(Path(sample) / "plan.json")
    return plan.get("view", "psf_flat")


def build(row, kind, sample, case_id):
    """One empty case from its control_original `row`: packet, truth, case row."""
    sample = Path(sample)
    row = resolve_case(sample, row)
    arrays, metadata = load_packet(row["prepared"])
    seed = seed_of(kind, row["source_id"])
    empty = empty_arrays(arrays, metadata, kind, seed)
    folder = sample / "light-curves" / case_id
    folder.mkdir(parents=True)
    save_packet(
        folder, empty, empty_metadata(metadata, empty, kind, case_id, row["case_id"])
    )
    origin = read(row["truth"])
    truth = {
        "case_id": case_id, "kind": kind, "source_id": str(row["source_id"]), "seed": seed,
        "transformation": kind, "from_case": row["case_id"],
        "from_packet": receipt(Path(row["prepared"]) / "photometry.npz"),
        "host": origin["host"], "lane": origin.get("lane", lane_of(sample)), "signals": [],
        "prepared": str(folder),
    }  # fmt: skip
    path = sample / "truth" / f"{case_id}.json"
    write(path, truth)
    return row | {
        "case_id": case_id, "kind": kind, "prepared": str(folder), "truth": str(path),
        "truth_sha256": digest(path), "packet_sha256": digest(folder / "packet.json"),
        "usable_cadences": int(empty["mask"].sum()), "n_signals": 0, "role": "empty",
        "host_weight": np.nan, "lane_weight": np.nan, "hz_stratum": False, "artifact_pair": None,
        **({"cross_lane": None, "psf_flat_twin": None} if "cross_lane" in row else {}),
    }  # fmt: skip


def add(sample, counts=COUNTS):
    """Empty curves into a built sample, hosts drawn from its control_original cases."""
    sample = Path(sample)
    cases = pd.read_parquet(sample / "cases.parquet")
    require(not cases.kind.isin(KINDS).any(), f"{sample} already holds empty curves")
    prefix = "sap-case" if lane_of(sample) == "sap_flat" else "case"
    originals = cases[cases.kind == "control_original"]
    rng = sb.rng_for("empty-curves", lane_of(sample))
    rows = []
    try:
        for kind, n in counts.items():
            pick = originals.sample(
                n=min(n, len(originals)), random_state=int(rng.integers(2**31))
            )
            for row in pick.to_dict("records"):
                case_id = sb.keyed(prefix, kind, row["source_id"], 0)[:24]
                rows.append(build(row, kind, sample, case_id))
        added = pd.DataFrame(rows)
        # Replaced whole, never half written: a running study may be reading it.
        staged = sample / "cases.parquet.adding"
        pd.concat([cases, added], ignore_index=True).to_parquet(staged)
    except BaseException:
        # Nothing of a failed addition stays (the sample's records are untouched).
        for row in rows:
            shutil.rmtree(row["prepared"])
            Path(row["truth"]).unlink()
        raise
    staged.replace(sample / "cases.parquet")
    for part in ("development", "holdout"):
        for label in ("all", "quick"):
            chosen = added[
                (added.partition == part) & (added.quick if label == "quick" else True)
            ]
            with open(sample / "manifests" / f"{part}-{label}.jsonl", "a") as stream:
                for row in chosen.itertuples():
                    stream.write(
                        json.dumps({"case_id": row.case_id, "prepared": row.prepared})
                        + "\n"
                    )
    summarise(sample)
    record = {"kinds": {k: int(v) for k, v in added.kind.value_counts().items()},
              "by_partition": added.partition.value_counts().to_dict(),
              "code": receipt(Path(__file__))}  # fmt: skip
    write(sample / "empty-curves.json", record)
    return record


def summarise(sample):
    """summary.json's case counts (by kind, part and partition) as cases.parquet holds them."""
    sample = Path(sample)
    cases = pd.read_parquet(sample / "cases.parquet")
    summary = read(sample / "summary.json")
    summary["cases"] = len(cases)
    for key, column in (
        ("by_kind", "kind"),
        ("by_part", "part"),
        ("by_partition", "partition"),
    ):
        if key in summary:
            summary[key] = {k: int(v) for k, v in cases[column].value_counts().items()}
    write(sample / "summary.json", summary)
    return summary


def audit(sample):
    """Every empty case rebuilt from its truth and its source packet, against storage."""
    cases = read_cases(sample)
    bad = []
    for row in cases[cases.kind.isin(KINDS)].to_dict("records"):
        truth = read(row["truth"])
        source = cases.set_index("case_id").loc[truth["from_case"], "prepared"]
        arrays, metadata = load_packet(source)
        rebuilt = empty_arrays(arrays, metadata, row["kind"], truth["seed"])
        stored, _ = load_packet(row["prepared"])
        if not all(
            np.array_equal(rebuilt[n], stored[n], equal_nan=True) for n in stored
        ):
            bad.append(row["case_id"])
    return {"audited": int(cases.kind.isin(KINDS).sum()), "mismatched": bad}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("add", "audit", "summarise"))
    parser.add_argument("sample", type=Path)
    args = parser.parse_args()
    command = {"add": add, "audit": audit, "summarise": summarise}[args.command]
    print(json.dumps(command(args.sample), indent=1))


if __name__ == "__main__":
    main()
