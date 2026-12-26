"""Review flags for vetted signals. Neither flag changes the five tests or BOI selection.

survey(v3) operates on the released Parquet files. Pass the directory containing
passed.parquet, dismissed/ and transits/. An eclipse match is a timing coincidence,
not a binary classification. The events are those retained by test three, so the
unmasked photometry must also be inspected before interpreting a match.
"""

from pathlib import Path

import numpy as np
import pandas as pd

# Exploratory screen fixed at the values used in the audit. The 30 ppt primary
# depth is the deep-eclipse threshold in the binary gate. At k > 0.6 the positive
# terms in the shape score saturate but negative hinge terms continue to grow.
ECLIPSE_DEPTH_PPT = 30.0
DEEP_FIT_PPT = 1000 * 0.6**2
RATIO_TOLERANCE = 0.005
BINARY_RULES = {
    "binary_odd_even_sigma",
    "binary_occultation_albedo",
    "binary_ellipsoidal_mass_ratio",
}
CLOCK = ["lane", "signal_id", "det_period", "det_tdur", "det_mes", "m_depth_ppt"]
EVENT = ["lane", "signal_id", "centre", "glitch", "coverage"]
MATCH = [
    "eclipse_lane", "eclipse_signal_id", "eclipse_rules", "eclipse_period",
    "eclipse_t0", "eclipse_mes", "eclipse_depth_ppt", "eclipse_ratio",
    "eclipse_primary", "eclipse_alternate", "eclipse_max_delta_days", "eclipse_limit_days",
]  # fmt: skip


def _binaries(frame):
    deep = frame[frame.m_depth_ppt > ECLIPSE_DEPTH_PPT]
    rules = deep.rules_fired.fillna("").str.split(";")
    return deep[rules.map(lambda r: not BINARY_RULES.isdisjoint(r)).astype(bool)]


def _match(p, rejected, times):
    """Return the strongest qualifying match, breaking ties by lane and signal."""
    if len(times) < 2:
        return None
    for r in rejected.itertuples():
        if r.det_mes <= p.det_mes:
            break
        ratio = p.det_period / r.det_period
        half = round(2 * ratio)
        if not (1 <= half <= 20) or half == 2:
            continue
        if abs(2 * ratio / half - 1) > RATIO_TOLERANCE:
            continue
        # The nearest eclipse has even half-cycle number at primary phase.
        cycles = (times - r.det_t0) / (r.det_period / 2)
        nearest = np.rint(cycles)
        delta = np.max(np.abs(cycles - nearest)) * r.det_period / 2
        limit = max(p.det_tdur, r.det_tdur) / 2
        if delta <= limit:
            primary = np.count_nonzero(nearest % 2 == 0)
            return (
                r.lane,
                r.signal_id,
                r.rules_fired,
                r.det_period,
                r.det_t0,
                r.det_mes,
                r.m_depth_ppt,
                ratio,
                primary,
                len(times) - primary,
                delta,
                limit,
            )
    return None


def review(passed, dismissed, events, group="source_id"):
    """One row per passed detection. Group paired calibration products by case_id.

    Compare both products to stronger rejected binary signals on the same source
    (or identical calibration realization). The period ratio must be within 0.5%
    of n/2, n = 1..20 except 2. Every non-glitch event with coverage >= 0.5 must
    lie within half the longer duration of primary or opposite phase.
    """
    keys = [group, "lane", "signal_id"]
    result = passed[keys].reset_index(drop=True).copy()
    if result.isna().any().any() or result.duplicated().any():
        raise ValueError("Missing or repeated passed detection key")
    result["flag_deep_fit"] = passed.m_depth_ppt.to_numpy() > DEEP_FIT_PPT
    rejected = _binaries(dismissed).sort_values(
        ["det_mes", "lane", "signal_id"], ascending=[False, True, True]
    )
    by_group = {k: v for k, v in rejected.groupby(group, sort=False)}
    eligible = passed[passed[group].isin(by_group)]
    usable = events[(~events.glitch) & (events.coverage >= 0.5)]
    usable = usable.merge(eligible[keys], on=keys, validate="m:1")
    centres = usable.groupby(keys, sort=False).centre
    records = []
    for p in eligible.itertuples():
        key = (getattr(p, group), p.lane, p.signal_id)
        if key not in centres.indices:
            raise ValueError(f"No usable events for {key}")
        times = centres.get_group(key).to_numpy()
        if len(times) != p.m_transits_good or not np.isfinite(times).all():
            raise ValueError(f"Incomplete transit evidence for {key}")
        match = _match(p, by_group[key[0]], times)
        if match:
            records.append(key + match)
    matches = pd.DataFrame(records, columns=keys + MATCH)
    result = result.merge(matches, on=keys, how="left", validate="1:1")
    result["flag_eclipse_alias"] = result.eclipse_signal_id.notna()
    for col in ("eclipse_primary", "eclipse_alternate"):
        result[col] = result[col].astype("Int64")
    return result


def _parts(v3, name):
    path = Path(v3) / name
    return (
        sorted(path.glob("*.parquet"))
        if path.is_dir()
        else [path.with_suffix(".parquet")]
    )


def survey(v3):
    """Compute review flags without reading any external light curves."""
    passed = pd.read_parquet(
        Path(v3) / "passed.parquet", columns=["source_id", *CLOCK, "m_transits_good"]
    )
    columns = ["source_id", *CLOCK, "det_t0", "rules_fired"]
    rejected = pd.concat(
        [
            _binaries(pd.read_parquet(file, columns=columns))
            for file in _parts(v3, "dismissed")
        ],
        ignore_index=True,
    )
    signals = (
        passed.signal_id[passed.source_id.isin(rejected.source_id)].unique().tolist()
    )
    events = pd.concat(
        [
            pd.read_parquet(path, columns=EVENT, filters=[("signal_id", "in", signals)])
            for path in _parts(v3, "transits")
        ],
        ignore_index=True,
    )
    events["source_id"] = events.signal_id.str.split(":").str[0].astype("int64")
    return review(passed, rejected, events)
