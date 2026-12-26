"""Observing and search inputs used to regenerate the v3 paper from the catalogue."""

import hashlib
import json
import pickle
from pathlib import Path
from urllib.parse import quote

import numpy as np
import pandas as pd

from calibration import localization as local
from calibration import localization_maps as maps
from calibration.population import catalogue_stellar
from common import DATA
from localizator import mast_pixels, pixel_maps, position


def manifest(catalogue, path):
    """Write the original v3 search requests, in the order submitted, without fetching FITS files."""
    source = pd.read_parquet(Path(catalogue) / "v3/sources.parquet")
    order = source.source_id.map(
        lambda s: hashlib.sha256(f"keplerx-v3-full-study:{s}".encode()).digest()
    )
    with Path(path).open("w") as stream:
        for r in source.loc[order.sort_values().index].itertuples():
            key = f"{r.kic:09d}" if r.kic > 0 else str(r.source_id)
            name = "kic" if r.kic > 0 else "gaia-dr3"
            uri = f"mast:HLSP/kbonus-bkg/lcs/{key[:4]}/{key}/hlsp_kbonus-bkg_kepler_kepler_{name}-{key}_kepler_v1.0_lc.fits"
            stellar = {
                "teff": r.search_teff,
                "logg": r.search_logg,
                "density_solar": r.search_density_solar,
            }
            url = "https://mast.stsci.edu/api/v0.1/Download/file?uri=" + quote(
                uri, safe=""
            )
            for lane in (
                ("psf_flat", "sap_flat") if r.finite_psf_flat_kbonus else ("sap_flat",)
            ):
                record = {
                    "case_id": f"{lane}:{r.source_id}",
                    "view": lane,
                    "url": url,
                    "sha256": r.raw_fits_sha256,
                    "stellar": stellar,
                }
                stream.write(json.dumps(record) + "\n")


def sources(v3):
    """Reconstruct the input sample, its search parameters, and observed quarters for passing stars."""
    from astropy.io import fits

    ref = v3 / "reference"
    file = (
        DATA
        / "kbonus/catalogue/hlsp_kbonus-bkg_kepler_kepler_source-catalog_kepler_v1.0_cat.fits"
    )
    data = fits.getdata(file)
    ids = np.array([int(x.split()[-1]) for x in data["gaia_designation"]])
    kic = data["kic"].astype("int64")
    pd.DataFrame({"source_id": ids, "kic": kic}).to_parquet(
        ref / "kbonus.parquet", index=False, compression="zstd"
    )
    pd.read_csv(
        DATA / "reference-catalogues/kepler_pipeline_target_ids.csv.gz"
    ).to_parquet(ref / "kepler-targets.parquet", index=False)
    color = pd.Series(data["phot_bp_mean_mag"] - data["phot_rp_mean_mag"], index=ids)
    table = pd.read_parquet(
        maps.INVENTORY,
        columns=[
            "source_id",
            "kic",
            "origin_tpf_kic",
            "ra_deg",
            "dec_deg",
            "phot_g_mean_mag",
            "teff_gspphot",
            "logg_gspphot",
            "ruwe",
            "parallax_snr",
            "finite_psf_flat_kbonus",
            "raw_fits_sha256",
        ],
    ).rename(columns={"ra_deg": "ra", "dec_deg": "dec", "phot_g_mean_mag": "G"})
    passed = pd.read_parquet(v3 / "passed.parquet", columns=["source_id"])
    names = table.source_id[table.source_id.astype("int64").isin(passed.source_id)]
    quarters = maps.star_quarters(names).sort_values(["source_id", "quarter"])
    table["kbonus_quarters"] = table.source_id.map(
        quarters.groupby("source_id").quarter.agg(lambda q: ",".join(map(str, q)))
    )
    table["source_id"] = table.source_id.astype("int64")
    table["bp_rp"] = table.source_id.map(color)
    cols = ("teff", "logg", "density_solar")
    values = (
        catalogue_stellar(t, g) for t, g in zip(table.teff_gspphot, table.logg_gspphot)
    )
    table[["search_" + c for c in cols]] = np.array(
        [[x[k] for k in cols] for x in values]
    )
    table.to_parquet(v3 / "sources.parquet", index=False, compression="zstd")
    return table.loc[table.source_id.isin(passed.source_id)]


def kois(v3):
    """Export the KOI reference and Gaia offsets needed for the observed host comparisons."""
    ref = v3 / "reference"
    table = pd.DataFrame(json.loads(local.KOI_TABLE.read_text()))[
        ["kepid", "kepoi_name", "kepler_name", "koi_disposition", "ra", "dec"]
    ]
    table.to_parquet(ref / "kois.parquet", index=False)
    names = set(pd.read_parquet(v3 / "contamination.parquet", columns=["koi"]).koi)
    signals = pd.read_csv(
        local.CATALOGUE / "kepler-ephemerides.csv", usecols=["kepler_signals"]
    )
    for tags in signals.kepler_signals.dropna():
        names.update(x.split()[1] for x in tags.split("; ") if x.startswith("KOI "))
    rows = []
    for h in table[table.kepoi_name.isin(names)].drop_duplicates("kepid").itertuples():
        stars, indices = position.neighbours(float(h.ra), float(h.dec), local.field())
        own = position.nearest(stars)
        for i in np.flatnonzero(np.hypot(*stars[:, :2].T) < 6):
            rows.append((int(h.kepid), int(indices[i]), *stars[i, :2], i == own))
    pd.DataFrame(
        rows, columns=["kic", "source_id", "east", "north", "nearest"]
    ).to_parquet(ref / "koi-field.parquet", index=False)


def mast(ref, sources):
    """Retain the MAST listing snapshot, including parents with no usable long-cadence file."""
    path = ref / "mast-lc.csv.gz"
    parents = set(sources.origin_tpf_kic[sources.origin_tpf_kic < pixel_maps.CUSTOM])
    if not path.exists():
        listings = maps.listings(sorted(parents))
        rows = [
            (p, ",".join(i["url"].rsplit("/", 1)[1][14:27] for i in q.values()))
            for p, q in listings.items()
        ]
        pd.DataFrame(rows, columns=["parent", "stamps"]).to_csv(path, index=False)
    if set(parent_quarters(path)) != parents:
        raise ValueError("MAST snapshot and survey parents differ")


def parent_quarters(path):
    rows = pd.read_csv(path, dtype={"stamps": str}, keep_default_na=False)
    return {
        r.parent: {mast_pixels.QUARTERS[x] for x in r.stamps.split(",") if x}
        for r in rows.itertuples()
    }


def map_record(key, parent, image, shift, receipts):
    lane, signal, quarter = key
    alternate = "inside" in image
    kic, url, sha = parent, None, None
    if alternate:
        if "tpf_kic" in image:
            kic, url, sha = (image[k] for k in ("tpf_kic", "tpf_url", "tpf_sha256"))
        else:
            kic, url, sha = receipts[key]
    n = len(image["empty"])
    noise = (
        np.sqrt(np.median((image["empty"] / image["error"]) ** 2) / 0.4549)
        if n
        else np.nan
    )
    return dict(
        lane=lane,
        signal_id=signal,
        parent_kic=parent,
        quarter=quarter,
        empty_phases=n,
        noise_over_errors=noise,
        shift_pixels=shift,
        alternate=alternate,
        tpf_kic=kic,
        alternate_url=url,
        alternate_sha256=sha,
    )


def quarters(v3):
    """Report each fitted quarter once, with its own shift and the aperture that supplied it."""
    backup = local.OUT / "alternate-tpfs.parquet"
    receipts = {}
    if backup.exists():
        receipts = {
            (r.lane, r.signal_id, r.quarter): (r.tpf_kic, r.tpf_url, r.tpf_sha256)
            for r in pd.read_parquet(backup).itertuples()
        }
    signals, _ = local.results()
    shifts = {
        (r.lane, r.signal_id, x["quarter"]): x["shift_pixels"]
        for r in signals.dropna(subset=["shift_by_quarter"]).itertuples()
        for x in r.shift_by_quarter
    }
    rows = []
    for path in sorted((local.OUT / "maps").glob("*.pickle")):
        for (lane, signal), images in pickle.loads(path.read_bytes()).items():
            for m in images:
                key = (lane, signal, m["quarter"])
                if key in shifts:
                    rows.append(
                        map_record(key, int(path.stem), m, shifts.pop(key), receipts)
                    )
    if shifts:
        raise ValueError(f"{len(shifts)} fitted quarters lack a map")
    pd.DataFrame(rows).to_parquet(
        v3 / "calibration/localization-quarters.parquet",
        index=False,
        compression="zstd",
    )
