"""Read registered calibration packets after moving a sample.

Use the current sample directory and the original packet identifiers. Never rewrite a
registered parquet file, manifest, or truth record when resolving a path.
"""

from pathlib import Path

import pandas as pd

from common import ROOT, require


def sample_root(sample):
    """The location of a registered sample, or its local copy under data/."""
    original = ROOT / sample["root"]
    local = ROOT / "data" / sample["name"]
    return original if original.is_dir() else local


def counterpart_path(sample, path):
    """A SAP case can use a PSF twin or a PSF packet made in the SAP sample itself."""
    path = Path(path)
    require(path.name not in ("", ".."), f"Invalid counterpart path: {path}")
    if path.parent.name == "light-curves":
        return sample.parent / "calibration-sample" / "light-curves" / path.name
    require(path.parent.name == "psf-flat", f"Unknown counterpart path: {path}")
    return sample / "psf-flat" / path.name


def resolve_case(sample, row):
    """Return one case or manifest job with current paths, preserving any other keys."""
    sample = Path(sample)
    case = row["case_id"]
    require(Path(case).name == case and case not in ("", ".."), f"Invalid case: {case}")
    require(Path(row["prepared"]).name == case, f"Packet and case differ: {case}")
    out = row | {"prepared": str(sample / "light-curves" / case)}
    if "truth" in row:
        require(
            Path(row["truth"]).name == f"{case}.json", f"Truth and case differ: {case}"
        )
        out["truth"] = str(sample / "truth" / f"{case}.json")
    if pd.notna(row.get("cross_lane")):
        out["cross_lane"] = str(counterpart_path(sample, row["cross_lane"]))
    return out


def read_cases(sample):
    """Rebase packet and truth paths, retaining parquet types in the other columns."""
    cases = pd.read_parquet(Path(sample) / "cases.parquet")
    keys = [k for k in ("case_id", "prepared", "truth", "cross_lane") if k in cases]
    rows = [resolve_case(sample, row) for row in cases[keys].to_dict("records")]
    cases[keys] = pd.DataFrame(rows, index=cases.index, columns=keys)
    return cases
