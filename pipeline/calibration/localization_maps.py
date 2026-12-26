"""Pixel depth maps of the survey's signals, their target pixel files streamed from MAST or read from disc.

localization_maps.py list                every signal to localize, and the KOIs seen through their neighbours
localization_maps.py run WORKERS [N]     the maps of every parent target not yet done (at most N of them)
localization_maps.py others WORKERS      the quarters whose pixels lie in another target's file, found by position
localization_maps.py inverted WORKERS    the same for the inverted light curves' signals that pass the gates
"""

import contextlib
import io
import pickle
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from calibration import survey_curves  # noqa: E402
from calibration.lane_census import INVENTORY  # noqa: E402
from calibration.sample_builder import LC2_COLUMNS, config  # noqa: E402
from calibration.sap_sample import VIEW, view_columns  # noqa: E402
from common import DATA  # noqa: E402
from localizator import mast_pixels, pixel_maps  # noqa: E402
from localizator.program import left_out  # noqa: E402
from photometry import program  # noqa: E402
from photometry.star_share import lc2_quarters  # noqa: E402

CATALOGUE = ROOT / "catalogues/2026-12-full-study"
OUT = ROOT / "results/calibration-studies/2026-12-23-localizer"
GATES = ROOT / "results/calibration-studies/2026-12-22-transit-gate"
DISCS = [DATA / "pixels/kepler"]
EXPOSURE = 0.02043361111111111
CONNECTIONS = 12


def targets():
    """Every signal that passes the gates, then the confirmed and candidate KOIs detected on a neighbour."""
    kept = pd.read_parquet(GATES / "survey-gates.parquet")
    koi = pd.read_csv(CATALOGUE / "koi-check.csv", dtype={"source_id": str})
    koi = koi[koi.disposition.isin(["CONFIRMED", "CANDIDATE"])]
    names = dict(zip(zip(koi.lane, koi.signal_id), koi.koi))
    kept["koi"] = [names.get(k) for k in zip(kept.lane, kept.signal_id)]
    rows = kept[kept.failed.isna() | kept.koi.notna()].copy()
    stars = pd.read_parquet(
        INVENTORY,
        columns=["source_id", "origin_tpf_kic", "ra_deg", "dec_deg", "phot_g_mean_mag"],
    )
    stars["source_id"] = stars.source_id.astype(str)
    rows = rows.merge(stars, on="source_id", how="left", validate="m:1")
    return (
        rows[rows.origin_tpf_kic.notna()]
        .astype({"origin_tpf_kic": int})
        .reset_index(drop=True)
    )


@lru_cache(maxsize=1)
def stored():
    """{KIC: files} of the pixel files on the discs."""
    files = {}
    for disc in DISCS:
        if disc.is_dir():
            for path in disc.glob("kplr*_lpd-targ.fits.gz"):
                files.setdefault(int(path.name[4:13]), {})[path.name] = path
    return files


def star_arrays(lane, source_id):
    program.source_table = survey_curves.source_table
    shard = survey_curves.shard_of(source_id)
    columns = (
        view_columns(VIEW)
        if lane == VIEW
        else {k: v for k, v in LC2_COLUMNS.items() if k != "raw"}
    )
    table = survey_curves.source_table(
        shard / "cadence.parquet", source_id, list(columns.values())
    )
    arrays = {k: table[name].to_numpy() for k, name in columns.items()}
    if lane == VIEW:
        arrays["star_share"], _ = program.star_shares(
            arrays["quarter"], *lc2_quarters(shard, source_id)
        )
    prepared, _ = program.prepare_arrays(arrays, config()["photometry"], lane)
    mask = prepared["mask"]
    return {k: np.asarray(prepared[k])[mask] for k in ("time", "cadence", "quarter")}


def usable_quarters(arrays, signals):
    near = np.zeros(len(arrays["time"]), bool)
    for period, t0, tdur, _ in signals:
        near |= (
            np.abs((arrays["time"] - t0 + 0.5 * period) % period - 0.5 * period)
            < 0.5 * tdur
        )
    return set(np.unique(arrays["quarter"][near]).tolist())


def opened(raw, request):
    """One target pixel file, every cadence; the caller intersects it with the light curve's."""
    from types import SimpleNamespace

    from astropy.io import fits

    from localizator.accelerated_model import decompress

    with fits.open(io.BytesIO(decompress(raw)), memmap=False) as hdus:
        headers = [hdu.header for hdu in hdus]
        table = hdus[1].data
        columns = {name: np.array(table[name]) for name in ("time", "flux", "flux_err")}
        cadence, quality = np.array(table["CADENCENO"]), np.array(table["QUALITY"])
    if headers[0]["KEPLERID"] != request:
        raise ValueError("Wrong parent TPF")
    return SimpleNamespace(
        headers=headers,
        quarter=int(headers[0]["QUARTER"]),
        cadence=cadence,
        clean=pixel_maps.clean(quality, request),
        **columns,
    )


def files_of(parent, quarters, client):
    """(quarter's bytes) of each needed quarter, from the discs when all are there, otherwise from MAST."""
    local = {}
    for name, path in stored().get(parent, {}).items():
        local[mast_pixels.QUARTERS.get(name.split("-")[1].split("_")[0])] = path
    listed = mast_pixels.listing(parent, client)
    items = [i for i in listed if i["quarter"] in quarters]
    for item in [i for i in items if i["quarter"] in local]:
        yield local[item["quarter"]].read_bytes()
    for _, raw in mast_pixels.fetch(
        [i for i in items if i["quarter"] not in local], client, CONNECTIONS
    ):
        yield raw


def parent_maps(parent, rows):
    """The maps of every signal of a parent's stars."""
    from astropy.wcs import WCS

    warnings.filterwarnings("ignore")
    started, stars = time.time(), []
    for (lane, source_id), group in rows.groupby(["lane", "source_id"]):
        signals = [(r.period, r.t0, r.tdur, r.left_out) for r in group.itertuples()]
        arrays = star_arrays(lane, source_id)
        stars.append(
            (lane, source_id, group, signals, arrays, usable_quarters(arrays, signals))
        )
    needed = set().union(*(s[-1] for s in stars))
    out = {(lane, signal): [] for lane, signal in zip(rows.lane, rows.signal_id)}
    size = 0
    client = mast_pixels.session(CONNECTIONS)
    for raw in files_of(parent, needed, client):
        size += len(raw)
        tpf = opened(raw, parent)
        header = tpf.headers[2]
        wcs = WCS(header)
        for lane, source_id, group, signals, arrays, quarters in stars:
            if tpf.quarter not in quarters:
                continue
            first = group.iloc[0]
            column, row = wcs.all_world2pix(first.ra_deg, first.dec_deg, 0)
            allowed = tpf.clean & np.isin(
                tpf.cadence, arrays["cadence"][arrays["quarter"] == tpf.quarter]
            )
            maps = pixel_maps.quarter_maps(
                tpf, allowed, signals, EXPOSURE, float(row), float(column)
            )
            if maps is None:
                continue
            shared = {k: v for k, v in maps.items() if k != "signals"} | {
                "wcs": wcs.to_header_string()
            }
            for i, found in maps["signals"].items():
                out[lane, group.signal_id.iloc[i]].append(shared | found)
    return parent, out, {"seconds": time.time() - started, "bytes": size}


def attempt(parent, rows):
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            return parent_maps(parent, rows)
    except Exception as error:  # noqa: BLE001 - one parent's failure is recorded, the others go on
        return parent, None, {"error": repr(error)[:300]}


def run(workers, limit=None, table="targets", folder="maps"):
    folder = OUT / folder
    folder.mkdir(parents=True, exist_ok=True)
    rows = pd.read_parquet(OUT / f"{table}.parquet")
    done = {int(p.stem) for p in folder.glob("*.pickle")}
    # The most wanted parents first, then those with the most signals.
    size = rows.groupby("origin_tpf_kic").agg(
        priority=("priority", "min"), signals=("signal_id", "size")
    )
    order = size.sort_values(
        ["priority", "signals"], ascending=[True, False], kind="stable"
    ).index
    todo = [p for p in order if p not in done][: int(limit) if limit else None]
    groups = dict(tuple(rows.groupby("origin_tpf_kic")))
    started, size, failed = time.time(), 0, 0
    with (
        ProcessPoolExecutor(int(workers)) as pool,
        open(OUT / "failures.txt", "a") as log,
    ):
        futures = [pool.submit(attempt, p, groups[p]) for p in todo]
        for n, future in enumerate(as_completed(futures), 1):
            parent, maps, info = future.result()
            if maps is None:
                failed += 1
                log.write(f"{parent}\t{info['error']}\n")
                log.flush()
            else:
                size += info["bytes"]
                part = folder / f"{parent}.part"
                part.write_bytes(pickle.dumps(maps, protocol=5))
                part.rename(folder / f"{parent}.pickle")
            if n % 50 == 0 or n == len(todo):
                spent = time.time() - started
                print(f"{n} of {len(todo)} parents, {failed} failed, {size / 1e9:.1f} GB, {size / 1e6 / spent:.0f} MB/s, "
                      f"{spent / 60:.1f} min, {(len(todo) - n) * spent / n / 60:.0f} min left", flush=True)  # fmt: skip


def unit(ra, dec):
    ra, dec = np.radians(ra), np.radians(dec)
    return np.column_stack(
        [np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)]
    )


def listings(parents):
    client = mast_pixels.session(24)
    with ThreadPoolExecutor(24) as pool:
        found = pool.map(
            lambda k: {i["quarter"]: i for i in mast_pixels.listing(int(k), client)},
            parents,
        )
        return dict(zip(parents, found, strict=True))


def star_quarters(sources):
    """(source, quarter) of every quarter of the light curves."""
    shards = {}
    for source in sources:
        shards.setdefault(survey_curves.shard_of(source), []).append(source)
    parts = [
        pd.read_parquet(
            shard / "quarter.parquet",
            columns=["source_id", "quarter"],
            filters=[("source_id", "in", names)],
        )
        for shard, names in shards.items()
    ]
    return pd.concat(parts, ignore_index=True).astype({"source_id": str})


def other_files(stars):
    """Files of targets within 45 arcsec for the quarters a star's own parent has none: (source, quarter, file)."""
    from scipy.spatial import cKDTree

    own = listings(sorted(stars.origin_tpf_kic.unique()))
    needed = star_quarters(stars.index)
    needed = needed[
        [
            q > 0 and q not in own[stars.origin_tpf_kic[s]]
            for s, q in zip(needed.source_id, needed.quarter)
        ]
    ]
    field = pd.read_parquet(
        INVENTORY, columns=["origin_tpf_kic", "ra_deg", "dec_deg"]
    ).dropna()
    field = field[field.origin_tpf_kic.between(1, pixel_maps.CUSTOM)]
    places = field.groupby("origin_tpf_kic")[["ra_deg", "dec_deg"]].mean()
    wanted = stars.loc[needed.source_id.unique()]
    chord, index = cKDTree(unit(places.ra_deg, places.dec_deg)).query(
        unit(wanted.ra_deg, wanted.dec_deg), k=6
    )
    near = {
        s: [
            int(places.index[j])
            for j, d in zip(index[n], chord[n])
            if d * 206265 < 45 and places.index[j] != wanted.origin_tpf_kic[s]
        ]
        for n, s in enumerate(wanted.index)
    }
    files = listings(sorted({k for ks in near.values() for k in ks}))
    rows = [
        (s, int(q), k, files[k][q])
        for s, q in zip(needed.source_id, needed.quarter)
        for k in [k for k in near[s] if q in files[k]][:2]
    ]
    print(
        len(needed),
        "star-quarters without the parent's file,",
        len({r[:2] for r in rows}),
        "with a neighbour's",
        flush=True,
    )
    return pd.DataFrame(rows, columns=["source_id", "quarter", "kic", "item"])


def other_maps(kic, item, rows):
    """One file's maps of the stars that lie in it: {(lane, signal): maps}."""
    from astropy.wcs import WCS

    warnings.filterwarnings("ignore")
    delivery, raw = next(iter(mast_pixels.fetch([item], mast_pixels.session(4), 4)))
    tpf = opened(raw, kic)
    wcs, found = WCS(tpf.headers[2]), {}
    for (lane, source_id), group in rows.groupby(["lane", "source_id"]):
        column, row = map(
            float, wcs.all_world2pix(group.ra_deg.iloc[0], group.dec_deg.iloc[0], 0)
        )
        inside = min(
            row, column, tpf.flux.shape[1] - 1 - row, tpf.flux.shape[2] - 1 - column
        )
        if inside < -1:
            continue
        arrays = star_arrays(lane, source_id)
        allowed = tpf.clean & np.isin(
            tpf.cadence, arrays["cadence"][arrays["quarter"] == tpf.quarter]
        )
        signals = [(r.period, r.t0, r.tdur, r.left_out) for r in group.itertuples()]
        maps = pixel_maps.quarter_maps(tpf, allowed, signals, EXPOSURE, row, column)
        for i, own in (maps or {"signals": {}})["signals"].items():
            shared = {k: v for k, v in maps.items() if k != "signals"}
            found[lane, group.signal_id.iloc[i]] = (
                shared
                | own
                | {
                    "wcs": wcs.to_header_string(),
                    "inside": inside,
                    "tpf_kic": int(kic),
                    "tpf_url": delivery["url"],
                    "tpf_sha256": delivery["sha256"],
                }
            )
    return found


def others(workers):
    """Adds the quarters found in other targets' files to the maps, each from the file its star lies deepest in."""
    rows = pd.read_parquet(OUT / "targets.parquet")
    rows = rows[rows.origin_tpf_kic < pixel_maps.CUSTOM]
    files = other_files(rows.drop_duplicates("source_id").set_index("source_id"))
    best = {}
    with (
        ProcessPoolExecutor(int(workers)) as pool,
        open(OUT / "failures.txt", "a") as log,
    ):
        futures = {
            pool.submit(
                other_maps,
                kic,
                group["item"].iloc[0],
                rows[rows.source_id.isin(group.source_id)],
            ): (kic, quarter)
            for (kic, quarter), group in files.groupby(["kic", "quarter"])
        }
        for future in as_completed(futures):
            try:
                found = future.result()
            except Exception as error:  # noqa: BLE001 - recorded, the others go on
                log.write(f"{futures[future]}\t{error!r}\n")
                continue
            for key, maps in found.items():
                at = (*key, maps["quarter"])
                if at not in best or maps["inside"] > best[at]["inside"]:
                    best[at] = maps
    parent = dict(zip(zip(rows.lane, rows.signal_id), rows.origin_tpf_kic))
    added = {}
    for (lane, signal, _), maps in best.items():
        added.setdefault(int(parent[lane, signal]), []).append(((lane, signal), maps))
    for kic, extra in added.items():
        path = OUT / "maps" / f"{kic}.pickle"
        stored_maps = pickle.loads(path.read_bytes())
        for key, maps in extra:
            if maps["quarter"] not in {m["quarter"] for m in stored_maps[key]}:
                stored_maps[key].append(maps)
        path.write_bytes(pickle.dumps(stored_maps, protocol=5))
    print(
        len(best),
        "signal-quarters of",
        len({k[:2] for k in best}),
        "signals added",
        flush=True,
    )


def inverted_targets():
    """Ordinary inversions with a complete passing verdict, before aperture selection."""
    from calibration import transit_gate

    stars = pd.read_parquet(INVENTORY, columns=["source_id", "origin_tpf_kic", "ra_deg", "dec_deg", "phot_g_mean_mag"])  # fmt: skip
    stars = stars.astype({"source_id": str})
    found = []
    for lane in ("psf_flat", "sap_flat"):
        for partition in ("development", "holdout"):
            cases = transit_gate.cases_of(lane, partition)
            cases = cases[cases.kind == "control_inverted"][["case_id", "source_id"]]
            rows = pd.read_parquet(GATES / f"signals-{lane}-{partition}-gates.parquet")
            rows = rows[rows.failed.isna() & rows.metric_errors.fillna("").eq("")].drop(
                columns=["source_id"], errors="ignore"
            )
            rows = rows.merge(cases.astype({"source_id": str}), on="case_id")
            for r in rows.itertuples():
                found.append({"lane": lane, "signal_id": f"{r.case_id}/{r.signal_id}", "source_id": r.source_id, "partition": partition,
                              "period": r.period, "t0": r.m_t0, "tdur": r.tdur, "depth_ppt": r.m_depth_ppt, "mes": r.mes})  # fmt: skip
    rows = (
        pd.DataFrame(found)
        .merge(stars, on="source_id", validate="m:1")
        .dropna(subset="origin_tpf_kic")
    )
    rows["origin_tpf_kic"], rows["priority"], rows["koi"] = (
        rows.origin_tpf_kic.astype(int),
        0,
        None,
    )
    return rows


def inverted(workers):
    """Measure the flux gains of passing ordinary inversions as a localization control."""
    rows = with_left_out(inverted_targets())
    rows.to_parquet(OUT / "targets-inverted.parquet")
    print(
        len(rows),
        "inverted signals in",
        rows.origin_tpf_kic.nunique(),
        "parents",
        flush=True,
    )
    run(workers, table="targets-inverted", folder="maps-inverted")


def star_left_out(lane, source_id, clocks):
    """The transits on glitch days of each of a light curve's signals."""
    arrays = star_arrays(lane, source_id)
    arrays["mask"] = np.ones(len(arrays["time"]), bool)
    return [left_out(arrays, clock, lane, EXPOSURE) for clock in clocks]


def with_left_out(rows, workers=6):
    """Every transit in the light curve counts, also one that the search masked."""
    groups = [
        (key, group.index, group[["period", "t0", "tdur"]].to_dict("records"))
        for key, group in rows.groupby(["lane", "source_id"])
    ]
    with ProcessPoolExecutor(workers) as pool:
        found = pool.map(
            star_left_out,
            [key[0] for key, _, _ in groups],
            [key[1] for key, _, _ in groups],
            [clocks for _, _, clocks in groups],
            chunksize=20,
        )
        left = {
            i: times
            for (_, index, _), lists in zip(groups, found, strict=True)
            for i, times in zip(index, lists, strict=True)
        }
    return rows.assign(left_out=[left[i] for i in rows.index])


def write_targets():
    rows = with_left_out(targets())
    here = set(stored())
    truth = rows[rows.koi.notna()].origin_tpf_kic
    first = rows.origin_tpf_kic.isin(set(truth)) | rows.origin_tpf_kic.isin(here)
    rows["priority"] = np.where(first, 0, 1)
    OUT.mkdir(parents=True, exist_ok=True)
    rows.to_parquet(OUT / "targets.parquet")
    print(len(rows), "signals of", rows.source_id.nunique(), "stars in", rows.origin_tpf_kic.nunique(), "parents;",
          int(rows.koi.notna().sum()), "KOIs on a neighbour;", rows.drop_duplicates("origin_tpf_kic").priority.value_counts().to_dict())  # fmt: skip


if __name__ == "__main__":
    {"list": write_targets, "run": run, "inverted": inverted, "others": others}[
        sys.argv[1]
    ](*sys.argv[2:])
