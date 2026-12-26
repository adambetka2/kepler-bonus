"""Publish measured positions against an existing, unchanged v3 search.

localization_export.py STUDY V3 [PREVIOUS_STUDY]
localization_export.py --check V3
STUDY is the output of localization.py apply. V3 is the catalogue/v3 directory.
The search keys and five-test pass list must match before any table is replaced.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from calibration import diagnostics  # noqa: E402

KEY = ["lane", "signal_id"]
TEXT = {"nearest_rival": str, "host_source_id": str}


def members(bois, kept):
    """Expand the actual product join. The old labels are unique only within a product."""
    rows = [
        (r.boi_id, lane, label, lane == r.lane)
        for r in bois.itertuples()
        for lane, label in zip(r.lanes.split("+"), r.boi_ids.split(), strict=True)
    ]
    pairs = pd.DataFrame(rows, columns=["boi_id", "lane", "product_id", "selected"])
    product = kept.loc[
        kept.boi, ["lane", "source_id", "boi_id", "signal_id", "localization"]
    ]
    result = pairs.merge(
        product.rename(columns={"boi_id": "product_id"}),
        on=["lane", "product_id"],
        validate="1:1",
        how="outer",
        indicator=True,
    )
    if not result._merge.eq("both").all():
        raise ValueError("BOI membership and product flags disagree")
    chosen = result[result.selected].set_index("boi_id", verify_integrity=True)
    columns = ["lane", "source_id", "signal_id"]
    expected = bois.set_index("boi_id", verify_integrity=True)[columns]
    if (
        not chosen.loc[expected.index, columns].equals(expected)
        or not chosen.localization.eq("ON_STAR").all()
    ):
        raise ValueError("BOI representative does not match the attributed product")
    result["flag_sap_position"] = result.lane.eq("sap_flat") & result.localization.ne(
        "ON_STAR"
    )
    return result.drop(columns="_merge")


def passed_rows(kept, original):
    """Require the same exact search keys and ephemerides before updating localization."""
    measured = kept.loc[kept.failed_gate.isna()].set_index(KEY, verify_integrity=True)
    old = original.set_index(KEY, verify_integrity=True)
    if len(measured) != len(old) or not old.index.isin(measured.index).all():
        raise ValueError("The set of passing detections changed")
    measured = measured.loc[old.index]
    if not old.source_id.equals(measured.source_id):
        raise ValueError("Mismatched source IDs")
    for col in ("period", "t0", "tdur", "mes"):
        np.testing.assert_allclose(
            measured[col], old["det_" + col], rtol=1e-12, atol=1e-12
        )
    columns = measured.loc[:, "localization":"boi"].columns.intersection(old.columns)
    if measured.localization.isna().any():
        raise ValueError("Missing position verdict")
    for col in columns:
        old[col] = measured[col].astype(old[col].dtype)
    return old.reset_index()[original.columns]


def check_positions(passed, bois):
    """Recreate the operational pixel cut and the BOI join from the released measurements."""
    from calibration.localization import merged
    from localizator.position import CONSISTENT, LIKELIEST, SEEN

    on = (
        (passed.pixel_snr >= SEEN)
        & (passed.pixel_snr_at_star >= SEEN)
        & (passed.offset_chi2 < CONSISTENT)
        & (passed.star_share_of_probability > LIKELIEST)
    )
    if (passed.offset_chi2 < 0).any() or not np.array_equal(
        on.fillna(False), passed.localization.eq("ON_STAR")
    ):
        raise ValueError("Invalid source attribution")
    fields = {f"det_{key}": key for key in ("period", "t0", "tdur", "mes")}
    rows = passed[
        [*KEY, "source_id", *fields, "localization", "pixel_snr_at_star", "boi"]
    ].rename(columns=fields)
    labels = rows.signal_id.str.split(":", expand=True)
    rows["boi_id"] = "BOI-" + labels[0] + "-" + labels[1].astype(int).astype(str)
    entries, chosen = merged(rows)
    if not np.array_equal(passed.index.isin(chosen), passed.boi):
        raise ValueError("Invalid product selection")
    cols = [*KEY, "source_id", "period", "t0", "tdur", "mes", "lanes", "boi_ids"]
    idx, lanes, names = zip(*entries, strict=True)
    rebuilt = rows.loc[list(idx)].assign(lanes=lanes, boi_ids=names)
    pd.testing.assert_frame_equal(
        rebuilt[cols].set_index(KEY).sort_index(),
        bois[cols].set_index(KEY).sort_index(),
        check_dtype=False,
        rtol=1e-12,
        atol=1e-12,
    )
    return members(bois, rows)


def check(v3):
    passed = pd.read_parquet(v3 / "passed.parquet")
    bois = pd.read_parquet(v3 / "candidates.parquet")
    pairs = check_positions(passed, bois)
    published = pd.read_parquet(v3 / "boi-members.parquet")
    pd.testing.assert_frame_equal(
        pairs.set_index(KEY).sort_index(),
        published[pairs.columns].set_index(KEY).sort_index(),
    )
    print(len(passed), "positions,", len(pairs), "members,", len(bois), "BOIs")


def changes(previous, kept, pairs):
    """Report crossings of the on-source cut and whether each changed the merged BOI list."""
    old = pd.read_csv(
        previous / "kept-signals.csv",
        dtype=TEXT,
        low_memory=False,
        float_precision="round_trip",
    )
    roster = pd.read_csv(
        previous / "bois.csv",
        dtype=TEXT,
        low_memory=False,
        float_precision="round_trip",
    )
    former = members(roster, old)
    cols = [
        "localization",
        "offset_chi2",
        "pixel_snr_at_star",
        "star_share_of_probability",
    ]

    def table(frame, membership):
        data = frame.loc[frame.failed_gate.isna(), [*KEY, "source_id", "period", *cols]]
        return data.merge(
            membership[[*KEY, "boi_id"]], on=KEY, how="left", validate="1:1"
        )

    data = table(old, former).merge(
        table(kept, pairs),
        on=[*KEY, "source_id", "period"],
        how="outer",
        suffixes=("_before", "_after"),
        validate="1:1",
        indicator=True,
    )
    if not data._merge.eq("both").all():
        raise ValueError("Original and current pass lists differ")
    moved = data.localization_before.eq("ON_STAR") != data.localization_after.eq(
        "ON_STAR"
    )
    return data.loc[moved].drop(columns="_merge")


def export(study, v3, previous=None):
    def load(name):
        return pd.read_csv(
            study / f"{name}.csv",
            dtype=TEXT,
            low_memory=False,
            float_precision="round_trip",
        )

    kept, bois = load("kept-signals"), load("bois")
    passed = passed_rows(kept, pd.read_parquet(v3 / "passed.parquet"))
    pairs = check_positions(passed, bois)
    review = diagnostics.survey(v3)
    pairs = pairs.merge(review, on=["source_id", *KEY], how="left", validate="1:1")
    if pairs.flag_deep_fit.isna().any():
        raise ValueError("Incomplete BOI diagnostics")
    pairs["flag_missing_score"] = (
        passed.set_index(KEY)
        .score.reindex(pairs.set_index(KEY).index)
        .isna()
        .to_numpy()
    )
    print(pairs.filter(regex="^flag_").sum().to_string())
    tables = {
        "passed": passed,
        "candidates": bois,
        "contamination": load("koi-check"),
        "boi-members": pairs,
    }
    if previous is not None:
        tables["attribution-changes"] = changes(previous, kept, pairs)
    for label in ("injections", "empty", "inverted"):
        name = f"localization-{label}"
        tables[f"calibration/{name}"] = pd.read_parquet(study / f"{name}.parquet")
    for name, table in tables.items():
        table.to_parquet(v3 / f"{name}.parquet", compression="zstd", index=False)
        print(name, len(table))


if __name__ == "__main__":
    if sys.argv[1] == "--check":
        check(Path(sys.argv[2]))
    else:
        export(*(Path(a) for a in sys.argv[1:]))
