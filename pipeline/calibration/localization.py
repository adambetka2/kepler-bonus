"""The localizer's calibration and the survey's positions, from the maps of calibration/localization_maps.py.

localization.py measure WORKERS     every signal's position and verdict, and tests in the same pixels: the S/N of
                                    nothing at the star, transits injected at the star and at a neighbour
localization.py inverted            the verdicts of the inverted light curves' signals, where nothing transits:
                                    localization-inverted.parquet
localization.py apply               the catalogue: kept-signals.csv with every position, bois.csv, koi-check.csv,
                                    localization-injections.parquet and localization-empty.parquet
"""

import hashlib
import json
import pickle
import sys
import time
import warnings
import zlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from localizator import gaia_field, position  # noqa: E402

OUT = ROOT / "results/calibration-studies/2026-12-23-localizer"
# Keep the original measurements for comparison. An old cache is incompatible with the new fit.
POSITIONS = "positions-v3"
INVERTED = "inverted-v3.parquet"
KOI_TABLE = ROOT / "data/calibration-sample-design/koi-cumulative-table.json"
FIELD = ROOT / "data/gaia-dr3-kepler-field"
CATALOGUE = ROOT / "catalogues/2026-12-full-study"
# The localization's columns in the catalogue, by the names measured here.
COLUMNS = {
    "verdict": "localization", "quarters": "localization_quarters", "x": "offset_east_arcsec", "y": "offset_north_arcsec",
    "offset": "offset_arcsec", "sigma": "sigma_arcsec", "behind": "offset_chi2", "best_snr": "pixel_snr", "star_snr": "pixel_snr_at_star",
    "share": "star_share_of_probability", "drop": "pixel_drop", "drop_error": "pixel_drop_error", "expected_drop": "expected_drop", "quarters_chi2": "quarters_chi2",
    "rival": "nearest_rival", "rival_separation": "rival_separation_arcsec", "rival_g": "rival_g", "rival_behind": "rival_chi2",
}  # fmt: skip
INJECTIONS = 2  # at the star, and as many at a neighbour
# The KOI test: the verdict had the light curve been its host's, and the host's place from the star.
HOST = {
    "host_source_id": "host_source_id", "host_separation_arcsec": "host_separation_arcsec",
    "host_x": "host_east_arcsec", "host_y": "host_north_arcsec", "host_g": "host_g", "host_verdict": "host_localization",
    "host_behind": "host_chi2", "host_share": "host_share_of_probability",
}  # fmt: skip
# The injection test, by the names of the catalogue.
TRIALS = {
    "parent": "parent_kic", "want": "injected_snr", "separation": "separation_arcsec", "error": "error_arcsec",
    "best_snr": "pixel_snr", "star_snr": "pixel_snr_at_star", "behind": "offset_chi2", "share": "star_share_of_probability",
    "sigma": "sigma_arcsec", "verdict": "localization", "g": "phot_g_mean_mag",
}  # fmt: skip


@lru_cache(maxsize=1)
def koi_hosts():
    return {k["kepoi_name"]: str(k["kepid"]) for k in json.loads(KOI_TABLE.read_text())}


@lru_cache(maxsize=1)
def hosts():
    """KOI name: (ra, dec) of its host."""
    table = pd.DataFrame(json.loads(KOI_TABLE.read_text()))
    return dict(
        zip(table.kepoi_name, zip(table.ra.astype(float), table.dec.astype(float)))
    )


@lru_cache(maxsize=1)
def field():
    return gaia_field.Field.load(FIELD)


@lru_cache(maxsize=1)
def targets():
    return pd.read_parquet(OUT / "targets.parquet").set_index(["lane", "signal_id"])


def tests(maps, responses, stars, own, rng):
    """The S/N at the star when nothing transits, and what becomes of transits injected at it or at a neighbour."""
    count = min(len(m["empty"]) for m in maps)
    if count < 5:
        return [], []
    nothing, injected = [], []
    motion = (stars[own][2], stars[own][3])
    distance = np.hypot(*(stars[:, :2] - stars[own, :2]).T)
    near = [k for k in np.flatnonzero((distance > 0.3) & (distance < 25)) if k != own]
    for k in range(count):
        others = [np.delete(m["empty"], k, axis=0) for m in maps]
        sky = position.Sky(
            responses, maps, motion, [m["empty"][k] for m in maps], others
        )
        nothing.append(sky.snr(*stars[own, :2], motion))
        if k >= 2 * INJECTIONS:
            continue
        source = own if k < INJECTIONS or not near else int(rng.choice(near))
        x, y, east, north, _ = stars[source]
        bottom = sky.quarters(x, y, (east, north))[:, 1].sum()
        if not bottom > 0:
            continue
        want = float(np.exp(rng.uniform(np.log(5), np.log(40))))
        drop = float(want / np.sqrt(bottom))
        nominal = float(position.flux(stars[source, 4]))
        for i, response in enumerate(responses):
            years = response.year - position.EPOCH
            image = response.image(x + east * years, y + north * years)
            sky.depths[i] = sky.depths[i] + drop * sky.whiten[i](image)
        found = position.locate(sky, stars, own)
        injected.append({
            "injected_drop": drop, "injected_flux": nominal, "feasible": drop <= position.FLUX_MARGIN * nominal,
            "at_star": source == own, "want": want, "separation": float(distance[source]),
            "error": float(np.hypot(found["x"] - x, found["y"] - y)), "best_snr": found["best_snr"],
            "star_snr": found["star_snr"], "behind": found["behind"], "share": found["share"],
            "sigma": float(np.sqrt(np.trace(found["covariance"]) / 2)), "verdict": position.verdict(found),
        })  # fmt: skip
    return nothing, injected


def as_host(sky, stars, names, own, host, r):
    """The verdict had the light curve been the known host's: the truth of a KOI seen through its neighbour."""
    x = (host[0] - r.ra_deg) * 3600 * np.cos(np.radians(r.dec_deg))
    y = (host[1] - r.dec_deg) * 3600
    distance = np.hypot(stars[:, 0] - x, stars[:, 1] - y)
    k = int(distance.argmin())
    if distance[k] > 3:
        return {}
    found = position.locate(
        position.Sky(sky.responses, sky.maps, tuple(stars[k][2:4])), stars, k
    )
    return {
        "host_source_id": str(names[k]),
        "host_separation_arcsec": float(np.hypot(*(stars[k, :2] - stars[own, :2]))),
        "host_x": float(stars[k][0]), "host_y": float(stars[k][1]), "host_g": float(stars[k][4]),
        "host_verdict": position.verdict(found), "host_behind": found["behind"], "host_share": found["share"],
    }  # fmt: skip


def one_file(path):
    warnings.filterwarnings("ignore")
    maps, rows, trials = pickle.loads(Path(path).read_bytes()), [], []
    shared = {}
    for key, quarters in maps.items():
        if key not in targets().index:
            continue
        r = targets().loc[key]
        base = {"lane": key[0], "signal_id": key[1], "parent": int(Path(path).stem)}
        if not quarters:
            rows.append(base | {"verdict": "NO_PIXELS"})
            continue
        stars, names = position.neighbours(r.ra_deg, r.dec_deg, field())
        own = position.nearest(stars)
        # Signals of one light curve share their quarters' coordinates.
        known = shared.setdefault((key[0], r.source_id), {})
        new = [m for m in quarters if m["quarter"] not in known]
        for m, response in zip(
            new,
            position.aligned(new, r.ra_deg, r.dec_deg, stars) if new else [],
            strict=True,
        ):
            known[m["quarter"]] = response
        responses = [known[m["quarter"]] for m in quarters]
        sky = position.Sky(responses, quarters, (stars[own][2], stars[own][3]))
        found = position.locate(sky, stars, own)
        covariance = found.pop("covariance")
        rival = found.pop("rival")
        found |= {
            "sxx": covariance[0, 0],
            "syy": covariance[1, 1],
            "sxy": covariance[0, 1],
        }
        found["shift_by_quarter"] = [
            {"quarter": int(m["quarter"]), "shift_pixels": float(np.hypot(*q.shift))}
            for m, q in zip(quarters, responses, strict=True)
        ]
        found["shift"] = float(
            np.median([q["shift_pixels"] for q in found["shift_by_quarter"]])
        )
        found["expected_drop"] = float(
            r.depth_ppt / 1e3 * position.flux(r.phot_g_mean_mag)
        )
        found["verdict"] = position.verdict(found)
        if rival is not None:
            found |= {
                "rival": str(names[rival]), "rival_g": float(stars[rival][4]),
                "rival_separation": float(np.hypot(*(stars[rival, :2] - stars[own, :2]))),
            }  # fmt: skip
        if isinstance(r.koi, str):
            found |= as_host(sky, stars, names, own, hosts()[r.koi], r)
        nothing, injected = tests(
            quarters,
            responses,
            stars,
            own,
            np.random.default_rng(zlib.crc32(key[1].encode())),
        )
        rows.append(base | found | {"nothing": nothing, "stars": len(stars)})
        trials += [base | t | {"g": float(stars[own][4])} for t in injected]
    return Path(path).stem, rows, trials


def attempt(path):
    try:
        return one_file(path)
    except Exception as error:  # noqa: BLE001 - recorded, the others go on
        return Path(path).stem, None, repr(error)[:300]


def measure(workers):
    """Positions of every map file not yet measured, appended in parts."""
    folder = OUT / POSITIONS
    folder.mkdir(parents=True, exist_ok=True)
    done = {}
    for part in folder.glob("files-*.json"):
        when = part.stat().st_mtime
        done |= {
            name: max(when, done.get(name, 0)) for name in json.loads(part.read_text())
        }
    files = sorted((OUT / "maps").glob("*.pickle"))
    todo = [p for p in files if p.stat().st_mtime > done.get(p.stem, 0)]
    started, names, rows, trials = time.time(), [], [], []
    stamp = int(started)

    def write(n):
        pd.DataFrame(rows).to_parquet(folder / f"signals-{stamp}-{n}.parquet")
        pd.DataFrame(trials).to_parquet(folder / f"trials-{stamp}-{n}.parquet")
        (folder / f"files-{stamp}-{n}.json").write_text(json.dumps(names))
        for part in (names, rows, trials):
            part.clear()

    with ProcessPoolExecutor(int(workers)) as pool:
        for n, future in enumerate(
            as_completed([pool.submit(attempt, str(p)) for p in todo]), 1
        ):
            name, found, extra = future.result()
            if found is None:
                with open(OUT / "failures.txt", "a") as log:
                    log.write(f"{name}\t{extra}\n")
            else:
                names.append(name)
                rows += found
                trials += extra
            if n % 500 == 0 or n == len(todo):
                write(n)
                print(
                    f"{n} of {len(todo)} files, {(time.time() - started) / 60:.1f} min",
                    flush=True,
                )


def inverted():
    """The inverted light curves' signals, placed by the light they gain in the pixels."""
    warnings.filterwarnings("ignore")
    from calibration.localization_maps import inverted_targets

    # Old map caches can also contain unresolved controls.
    keys = ["lane", "signal_id"]
    active = inverted_targets().set_index(keys, verify_integrity=True).index
    table = (
        pd.read_parquet(OUT / "targets-inverted.parquet")
        .set_index(keys, verify_integrity=True)
        .loc[active]
    )
    rows = []
    for path in sorted((OUT / "maps-inverted").glob("*.pickle")):
        for key, quarters in pickle.loads(path.read_bytes()).items():
            if key not in table.index:
                continue
            r = table.loc[key]
            row = {"lane": key[0], "signal_id": key[1], "verdict": "NO_PIXELS"}
            if quarters:
                stars, _ = position.neighbours(r.ra_deg, r.dec_deg, field())
                own = position.nearest(stars)
                responses = position.aligned(quarters, r.ra_deg, r.dec_deg, stars)
                sky = position.Sky(
                    responses,
                    quarters,
                    tuple(stars[own][2:4]),
                    [-m["depth"] for m in quarters],
                )
                found = position.locate(sky, stars, own)
                row["verdict"] = position.verdict(found)
                row |= {
                    k: found[k] for k in ("best_snr", "star_snr", "behind", "share")
                }
            rows.append(row)
    rows = pd.DataFrame(rows).merge(
        table.reset_index(), on=["lane", "signal_id"], validate="1:1"
    )
    if len(rows) != len(table):
        raise ValueError("Missing inverted control position")
    rows.drop(columns=["left_out"]).to_parquet(OUT / INVERTED)
    rows[["partition", "lane", "source_id", "signal_id", "period", "t0", "tdur", "mes", "depth_ppt", "verdict",
          "best_snr", "star_snr", "behind", "share"]].rename(columns=COLUMNS).to_parquet(
        CATALOGUE / "localization-inverted.parquet", index=False
    )  # fmt: skip
    print(pd.crosstab(rows.verdict, rows.lane, margins=True).to_string())


def latest_batches(folder):
    """Use the last complete measurement of each aperture for both signals and injections."""
    latest = {}
    for manifest in sorted(
        folder.glob("files-*.json"), key=lambda p: p.stat().st_mtime_ns
    ):
        for name in json.loads(manifest.read_text()):
            latest[int(name)] = manifest
    if not latest:
        raise FileNotFoundError(f"Run localization.py measure before using {folder}")
    groups = {}
    for parent, manifest in latest.items():
        path = OUT / "maps" / f"{parent}.pickle"
        if path.exists() and path.stat().st_mtime_ns > manifest.stat().st_mtime_ns:
            raise ValueError(f"{path} changed since localization")
        groups.setdefault(manifest.stem.removeprefix("files-"), set()).add(parent)
    return groups


def measurements(folder, batches, kind):
    parts = []
    for stamp, parents in batches.items():
        data = pd.read_parquet(folder / f"{kind}-{stamp}.parquet")
        if not data.empty:
            parts.append(data[data.parent.isin(parents)])
    return pd.concat(parts, ignore_index=True)


def results():
    folder = OUT / POSITIONS
    batches = latest_batches(folder)
    signals = measurements(folder, batches, "signals")
    trials = measurements(folder, batches, "trials")

    keys = ["lane", "signal_id"]
    present = signals.set_index(keys, verify_integrity=True).index
    missing = targets().index.difference(present)
    if len(missing):
        raise ValueError(f"{len(missing)} localization targets have no measurement")
    trials = trials[trials.set_index(keys).index.isin(targets().index)]
    seen = signals.best_snr.notna()
    signals.loc[seen, "verdict"] = [
        position.verdict(r) for r in signals[seen].to_dict("records")
    ]
    keep = [c for c in targets() if c not in signals]
    return signals.merge(
        targets()[keep].reset_index(),
        on=["lane", "signal_id"],
        how="inner",
        validate="1:1",
    ), trials


def kepler_hosts(signals):
    """How many different Kepler targets show a signal: `KOI K00001.01 ...; TCE KIC 1-1; KEB KIC 2 morph ...`."""
    if not isinstance(signals, str):
        return 0
    table = koi_hosts()
    return len(
        {
            table.get(w[1]) if w[0] == "KOI" else w[2].split("-")[0]
            for w in map(str.split, signals.split("; "))
        }
    )


def same_period(a, b):
    """Periods within 0.1%."""
    return abs(a.period - b.period) < 0.001 * a.period


def same_signal(a, b):
    """Whether two signals of one star are the same transits."""
    phase = (a.t0 - b.t0) % a.period
    return same_period(a, b) and min(phase, a.period - phase) < max(a.tdur, b.tdur)


def merged(rows):
    """One row per signal of a star: (its row, products, identifiers), and the BOIs' rows.

    A signal is a BOI when it is localized on its star in at least one product.
    """
    entries, chosen = [], set()
    for _, group in rows.groupby("source_id", sort=True):
        group = list(
            group.sort_values(["lane", "mes"], ascending=[True, False]).itertuples()
        )
        used = set()
        for a in group:
            if a.Index in used:
                continue
            same = [
                b
                for b in group
                if b.lane != a.lane and b.Index not in used and same_signal(a, b)
            ]
            twin = min(same, key=lambda b: abs(b.period - a.period), default=None)
            pair = [a] + ([twin] if twin is not None else [])
            used |= {r.Index for r in pair}
            verdicts = {r.localization for r in pair}
            if "ON_STAR" not in verdicts:
                continue
            best = max(
                (r for r in pair if r.localization == "ON_STAR"),
                key=lambda r: r.pixel_snr_at_star,
            )
            chosen |= {r.Index for r in pair}
            entries.append(
                (
                    best.Index,
                    "+".join(r.lane for r in pair),
                    " ".join(r.boi_id for r in pair),
                )
            )
    return entries, chosen


def check_kois(signals):
    """The KOIs seen through a neighbour: each signal's verdict, its best position's distance from the KOI's host, and
    the verdict had the light curve been the host's (`host_*`, the host from Gaia DR3 within 3 arcsec)."""
    table = pd.read_csv(CATALOGUE / "koi-check.csv", dtype={"source_id": str})
    table = table[
        ["lane", "signal_id", "source_id", "parent_kic", "koi", "disposition"]
    ]
    table = table.merge(signals, on=["lane", "signal_id"], how="left", validate="1:1")
    ra, dec = np.array([hosts()[k] for k in table.koi]).T
    east = (ra - table.ra_deg) * 3600 * np.cos(np.radians(table.dec_deg))
    north = (dec - table.dec_deg) * 3600
    table["host_distance_arcsec"] = np.hypot(
        table.offset_east_arcsec - east, table.offset_north_arcsec - north
    )
    table["star_host_distance_arcsec"] = np.hypot(east, north)
    table.drop(columns=["ra_deg", "dec_deg"]).to_csv(
        CATALOGUE / "koi-check.csv", index=False
    )


def record_counts(kept, bois):
    """audit.json, koi-check.json and SHA256SUMS of the finished catalogue."""
    audit = json.loads((CATALOGUE / "audit.json").read_text())
    audit = {
        k: v
        for k, v in audit.items()
        if k.startswith(("cases", "error", "cross_lane", "signals"))
    }
    for lane, group in kept.groupby("lane"):
        passed = group[group.failed_gate.isna()]
        audit |= {
            f"kept {lane} dismissed by gate {k}": int(v)
            for k, v in group.failed_gate.value_counts().items()
        }
        audit[f"kept {lane} passing every gate"] = len(passed)
        audit |= {
            f"kept {lane} localization {k}": int(v)
            for k, v in passed.localization.value_counts().items()
        }
        audit[f"kept {lane} BOI"] = int(group.boi.sum())
    audit |= {
        "BOIs, one per signal across lanes": len(bois),
        "BOIs in both lanes": int(bois.lanes.str.contains("+", regex=False).sum()),
        "BOI sources": int(bois.source_id.nunique()),
        "BOIs with a KOI's, binary's or TCE's ephemeris": int(
            bois.kepler_signals.notna().sum()
        ),
    }
    (CATALOGUE / "audit.json").write_text(
        json.dumps(dict(sorted(audit.items())), indent=1) + "\n"
    )
    koi = pd.read_csv(CATALOGUE / "koi-check.csv")
    koi["localization"] = koi.localization.fillna("NOT_RUN")
    counts = koi.groupby(["lane", "disposition", "localization"]).size()
    (CATALOGUE / "koi-check.json").write_text(
        json.dumps({" | ".join(k): int(v) for k, v in counts.items()}, indent=1) + "\n"
    )
    names = [
        "bois.csv",
        "kept-signals.csv",
        "kepler-ephemerides.csv",
        "koi-check.csv",
        "audit.json",
        "koi-check.json",
        "localization-injections.parquet",
        "localization-empty.parquet",
        "localization-inverted.parquet",
    ]
    sums = [
        f"{hashlib.sha256((CATALOGUE / n).read_bytes()).hexdigest()}  {n}\n"
        for n in names
    ]
    (CATALOGUE / "SHA256SUMS").write_text("".join(sums))


def own_names(bois):
    """Each BOI its own name: of BOIs of a star that share one, the later is named after the star's last detection."""
    from calibration.transit_gate import survey_rows

    # Keep identifiers for unchanged product detections, even when the strongest
    # position switches products. Retired names must not migrate to a new signal.
    previous = CATALOGUE / "bois.csv"
    ids = ["lanes", "boi_ids"]
    old = (
        pd.read_csv(previous, usecols=ids + ["boi_id"])
        if previous.exists()
        else pd.DataFrame(columns=ids + ["boi_id"])
    )
    names = bois[ids].merge(old, how="left", on=ids, validate="1:1").boi_id
    fresh = names.isna()
    names = names.fillna(bois.boi_id)
    taken = fresh & (names.isin(old.boi_id) | names.duplicated())
    stars = set(bois.source_id[taken])
    last = {}
    cases = {f"{lane}:{s}" for s in stars for lane in ("psf_flat", "sap_flat")}
    for row in survey_rows("chunks", cases) if stars else []:
        star = row["case_id"].split(":")[1]
        for signal in row.get("signals") or []:
            number = int(signal["signal_id"].split(":")[1])
            last[star] = max(last.get(star, 0), number)
    for name in old.boi_id:
        _, star, n = name.split("-")
        last[star] = max(last.get(star, 0), int(n))
    for i in bois.index[taken]:
        star = bois.source_id[i]
        last[star] += 1
        names[i] = f"BOI-{star}-{last[star]}"
    if not names.is_unique:
        raise ValueError("Nonunique BOI names")
    return bois.assign(boi_id=names)


def apply():
    """The localization of every signal that passes the gates, and the BOIs: those whose light comes from their star."""
    signals, trials = results()
    trials = trials.sort_values(["lane", "signal_id", "want"]).reset_index(drop=True)
    signals = signals.sort_values(["lane", "signal_id"]).reset_index(drop=True)
    trials.rename(columns=TRIALS).to_parquet(
        CATALOGUE / "localization-injections.parquet", index=False
    )
    empty = signals[["lane", "signal_id", "nothing"]].explode("nothing").dropna()
    empty.rename(columns={"nothing": "pixel_snr_at_star"}).astype(
        {"pixel_snr_at_star": float}
    ).to_parquet(CATALOGUE / "localization-empty.parquet", index=False)
    signals["offset"] = np.hypot(signals.x, signals.y)
    along = (
        signals.x**2 * signals.sxx
        + signals.y**2 * signals.syy
        + 2 * signals.x * signals.y * signals.sxy
    ) / signals.offset**2
    # Radial error is isotropic by convention at zero displacement.
    along = along.where(signals.offset != 0, (signals.sxx + signals.syy) / 2)
    signals["sigma"] = np.sqrt(along.where(along > 0))
    places = ["ra_deg", "dec_deg"]
    signals = signals[["lane", "signal_id", *places, *COLUMNS, *HOST]].rename(
        columns=COLUMNS | HOST
    )
    check_kois(signals)
    signals = signals.drop(columns=[*places, *HOST.values()])
    kept = pd.read_csv(
        CATALOGUE / "kept-signals.csv",
        dtype={"source_id": str},
        low_memory=False,
        float_precision="round_trip",
    )
    first = list(kept)[: list(kept).index("metric_errors") + 1]
    kept = kept[
        first
        + [
            "stellar_radius_rsun",
            "implied_radius_rj",
            "flag_implied_radius",
            "failed_gate",
        ]
    ]
    kept = kept.merge(signals, on=["lane", "signal_id"], how="left", validate="1:1")
    known = pd.read_csv(CATALOGUE / "kepler-ephemerides.csv")
    kept = kept.merge(known, on=["lane", "signal_id"], how="left", validate="1:1")
    kept["kepler_hosts"] = kept.kepler_signals.map(kepler_hosts)
    dismissed = kept.failed_gate.notna()
    kept.loc[dismissed, list(COLUMNS.values())] = None
    if kept.loc[~dismissed, "localization"].isna().any():
        raise ValueError("Missing position for a passing detection")
    kept["localization"] = kept.localization.where(~dismissed, "NOT_RUN")
    entries, chosen = merged(kept[~dismissed])
    kept["boi"] = kept.index.isin(chosen)
    kept.to_csv(CATALOGUE / "kept-signals.csv", index=False)
    gates = pd.read_parquet(
        ROOT
        / "results/calibration-studies/2026-12-22-transit-gate/survey-gates.parquet"
    )
    gates = gates[
        ["lane", "signal_id", *[c for c in gates if c.startswith("transits")]]
    ]
    index, lanes, names = zip(*entries, strict=True)
    bois = (
        kept.loc[list(index)]
        .drop(columns=["failed_gate", "boi"])
        .assign(lanes=lanes, boi_ids=names)
    )
    bois = bois.merge(gates, on=["lane", "signal_id"], how="left", validate="1:1")
    bois = own_names(bois)
    bois.to_csv(CATALOGUE / "bois.csv", index=False)
    record_counts(kept, bois)
    print(pd.crosstab(kept.localization, kept.lane, margins=True).to_string())
    print(
        len(bois),
        "BOIs of",
        bois.source_id.nunique(),
        "stars;",
        int(bois.lanes.str.contains(r"\+").sum()),
        "in both products",
    )


if __name__ == "__main__":
    {"measure": measure, "apply": apply, "inverted": inverted}[sys.argv[1]](
        *sys.argv[2:]
    )
