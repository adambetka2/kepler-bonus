"""The SAP Flat lane's calibration sample.

Every case runs through production's SAP preparation: the stitched SAP,
flattened as KBonus flattens PSF, then decrowded by the modelled star share.
Signals go into the raw stitched SAP, before preparation.

The sample has three parts:

- twin: each PSF Flat sample case whose truth carries over, on the same
  source's SAP, under its own case ID;
- PSF Flat lane hosts, SAP kinds: SAP-aperture blends on the PSF sample's
  blend candidates, and SAP-measured artifacts on its artifact hosts;
- SAP-only hosts (no PSF Flat flux, 155,624 of the lane's 406,547 curves):
  the PSF plan at the SAP-only lane's share of it, with leaks measured on SAP.

Artifact controls are chosen across the whole lane from the SAP census.

The sky: each quarter's true star share is production's model (scale 1.05)
times exp(curve + season + quarter terms), capped at 1 and keyed by source.
Signals on the star are diluted by that share.

A blend takes a fixed part of each quarter's foreign light, with its own season
and quarter scatter. Those numbers were measured on curves leaking Kirk et al.
(2016) binaries.
"""

import argparse
import json
import math
import shutil
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.io import fits

from calibration import artifacts
from calibration import population as pop
from calibration import sample_builder as sb
from calibration.lane_census import (
    CADENCE_DAYS,
    CENSUS_CADENCES,
    DESIGN,
    INDEX,
    array_features,
    census_matrices,
    lane,
    prepare_lc2,
    read_lc2,
    single_threaded,
)
from calibration.paths import counterpart_path, read_cases
from calibration.signal_injection import binary_flux, transit_flux
from common import (
    ROOT,
    digest,
    load_packet,
    phase,
    read,
    receipt,
    require,
    save_packet,
    write,
)
from photometry.program import (
    EXCLUSION_BITS,
    locate_source,
    prepare_arrays,
    share_by_quarter,
    source_table,
    star_shares,
    view_columns,
)
from photometry.star_share import (
    SHARE_SCALE,
    expected_flux,
    fits_quarters,
    kepler_band_mag,
    lc2_quarters,
)

VIEW = "sap_flat"
PSF_SAMPLE = ROOT / "data/calibration-sample"
CENSUS = DESIGN / "sap-lane-census"
MODELS = DESIGN / "artifact-models-sap"
PSF_MODELS = DESIGN / "artifact-models"
LEAKS = DESIGN / "sap-leakage.parquet"
FLARES = DESIGN / "sap-flares.parquet"
# Gaia DR3 vari_eclipsing_binary in the Kepler field's source ranges (query.adql there).
GAIA_BINARIES = DESIGN / "dilution-test-on-gaia-binaries/gaia-dr3-eb-lane-pixels.csv"
BINARIES = DESIGN / "sap-gaia-binaries.parquet"
QUARTERS = 18
FITS_NAMES = {"flux": "SAP_FLUX", "error": "SAP_FLUX_ERR", "time": "TIME",
              "cadence": "CADENCENO", "quarter": "QUARTER", "quality": "SAP_QUALITY",
              "flatten_mask": "FLATTEN_MASK"}  # fmt: skip
# PSF Flat sample kinds whose truth holds on SAP. Blends and artifacts are
# rebuilt with SAP's own models; artifact controls are chosen on SAP.
TWINNED = (
    "control_original", "control_inverted", "control_scrambled", "synthetic_planet",
    "hz_planet", "synthetic_binary", "contamination", "known_planet", "validated_boi",
)  # fmt: skip
STAR_SIGNALS = ("synthetic_planet", "hz_planet", "synthetic_binary")
REAL = ("contamination", "known_planet", "validated_boi", "real_binary")
# 155,624 SAP-only curves against 250,923 PSF Flat lane curves.
SAP_ONLY_SHARE = 155624 / 250923


def scaled(counts):
    return {k: int(round(v * SAP_ONLY_SHARE)) for k, v in counts.items()}


PLAN = {
    "seed": sb.SEED,
    "view": VIEW,
    "psf_sample": "calibration-sample (revision 5)",
    "twinned_kinds": list(TWINNED),
    # ln(true share / model): Gaia DR3 binaries' decrowded SAP eclipses (S/N > 50),
    # results/calibration-audits/2026-12-05-sap-sample/share-error.json.
    "sky": {"share_scale": SHARE_SCALE, "curve_sd": 0.08, "season_sd": 0.06,
            "quarter_sd": 0.02},  # fmt: skip
    # ln(blend share / foreign light) beyond the star's own share errors, by the curve's
    # modelled share: blend-sky.json in the same folder (1,936 curves leaking Kirk binaries).
    "blend_sky": {"share_knots": [0.1, 0.3, 0.5, 0.7, 0.9],
                  "season_sd": [0.045, 0.084, 0.124, 0.184, 0.225],
                  "quarter_sd": [0.026, 0.034, 0.043, 0.044, 0.044]},  # fmt: skip
    "sap_only": {
        "planet_hosts": round(5000 * SAP_ONLY_SHARE),
        "second_planet_hosts": round(5000 * SAP_ONLY_SHARE),
        "class_floors": scaled(sb.PLAN["class_floors"]),
        "inverted_controls": round(800 * SAP_ONLY_SHARE),
        "scrambled_controls": round(400 * SAP_ONLY_SHARE),
        "artifact_copies_per_class": round(400 * SAP_ONLY_SHARE),
        "artifact_first_host": round(800 * SAP_ONLY_SHARE),
        "q2_comb_extra_hosts": round(400 * SAP_ONLY_SHARE),
        "synthetic_binaries": round(600 * SAP_ONLY_SHARE),
        "synthetic_blend_candidates": round(800 * SAP_ONLY_SHARE),
        "contamination": scaled({"eclipsing_binary": 700, "koi_false_positive": 600,
                                 "koi_planet": 200}),  # fmt: skip
    },
    # Share of a SAP-aperture blend's decrowded depth that PSF Flat keeps (its counterpart's
    # blend): 5,750 real leaks of Kirk binaries and KOIs measured in both lanes,
    # results/calibration-audits/2026-12-05-sap-sample/blend-psf-residual.json.
    "blend_psf_residual": {"q": [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1.0],
                           "r": [-1.0, -0.1459, -0.0511, -0.0083, 0.0047, 0.0106, 0.0161, 0.0224, 0.0295, 0.0381, 0.0482, 0.0593, 0.074, 0.0906, 0.1112, 0.1385, 0.1767, 0.239, 0.3426, 0.5562, 1.0]},  # fmt: skip
    "artifact_controls": 600,
    # Gaia DR3 eclipsing binaries among the lane's own sources, on their own SAP at the
    # ephemeris refined there, where it shows (S/N 7.1+); some also inverted.
    "real_binaries": 800,
    "real_binary_min_snr": 7.1,
    "inverted_binaries": 300,
    # The lane's most flaring red curves (5+ flares off focal-plane events, at most one dip of
    # the same shape per five flares), inverted: each flare becomes a sharp dip.
    "inverted_flares": 300,
    "flare_min_events": 5,
    # A SAP-only host's first planet is proposed against its own SAP noise, proposals deeper
    # than 30,000 ppm on the star taking a tenth of their boost; its second against a PSF
    # Flat lane host's noise and usable days at its G (PSF Flat's depths at that brightness).
    "deep_proposal": [30000, 0.1],
    "sap_only_reference_draw": 1,
} | {
    k: sb.PLAN[k]
    for k in (
        "multi_fractions", "period_range_days", "radius_range_earth", "proposals_per_host",
        "scramble_block_cadences", "blend_dilution_range", "blend_min_foreign_light",
        "contamination_min_snr", "eclipsing_binary_fraction", "hz_panel", "quick_fraction",
        "minimum_free_gib", "smoother",
    )
}  # fmt: skip


@lru_cache(maxsize=1)
def sap_models():
    return artifacts.models(str(MODELS))


# ---------------------------------------------------------------- light curves


def sap_arrays(source_id, fits_path=None):
    """The stitched SAP, its cadence columns and each cadence's modelled share."""
    if fits_path:
        with fits.open(fits_path, memmap=False) as hdus:
            table = hdus["LIGHTCURVE_STITCHED"].data
            arrays = {k: np.array(table[n]) for k, n in FITS_NAMES.items()}
            measured = fits_quarters(hdus)
        provenance = {"kbonus_fits": receipt(fits_path)}
    else:
        columns = view_columns(VIEW)
        folder = locate_source(str(source_id), INDEX)
        table = source_table(
            folder / "cadence.parquet", str(source_id), list(columns.values())
        )
        arrays = {k: table[n].to_numpy() for k, n in columns.items()}
        measured = lc2_quarters(folder, str(source_id))
        provenance = {"shard": str(folder)}
    arrays["star_share"], provenance["star_share"] = star_shares(
        arrays["quarter"], *measured
    )
    return arrays, provenance


def base_metadata(host, stellar):
    return {
        "schema": 1,
        "source_id": str(host["source_id"]),
        "kic": host.get("kic"),
        "parent_kic": host.get("parent_kic"),
        "ra_deg": host.get("ra_deg"),
        "dec_deg": host.get("dec_deg"),
        "time_system": "BKJD_TDB",
        "exposure_days": sb.EXPOSURE_DAYS,
        "stellar": stellar,
        "additional_detrending": False,
    }


def prepare_sap(base, arrays, provenance):
    """Prepared SAP Flat, the raw stitched SAP in its order, and packet metadata."""
    raw = np.asarray(arrays["flux"], float)
    prepared, scales = prepare_arrays(arrays, sb.config()["photometry"], VIEW)
    good = prepared["mask"]
    time = prepared["time"][good]
    metadata = dict(base) | {
        "view": VIEW,
        "flux_convention": "stitched SAP flattened as KBonus flattened PSF, decrowded per quarter",
        "provenance": provenance,
        "normalization_by_quarter": scales,
        "star_share_by_quarter": share_by_quarter(prepared),
        "exclusion_bit_definitions": EXCLUSION_BITS,
        "stored_cadences": len(prepared["time"]),
        "usable_cadences": int(good.sum()),
        "baseline_days": float(np.ptp(time)),
        "first_valid_bkjd": float(time.min()),
        "last_valid_bkjd": float(time.max()),
        "median_formal_error_ppm": float(np.median(prepared["error"][good]) * 1e6),
    }
    return prepared, raw[prepared["native_index"]], metadata


def with_flat(prepared, metadata, flat):
    """A change measured on prepared curves added after preparation, quarters renormalized."""
    result = {name: value.copy() for name, value in prepared.items()}
    scales = metadata["normalization_by_quarter"]
    normalization = {}
    for q, level in scales.items():
        group = prepared["quarter"] == int(q)
        usable = group & prepared["mask"]
        native = prepared["native_flux"][group] + flat[group] * level
        new = float(np.median(prepared["native_flux"][usable] + flat[usable] * level))
        result["native_flux"][group] = native
        result["flux"][group] = native / new
        result["error"][group] = prepared["native_error"][group] / new
        normalization[q] = new
    return result, metadata | {"normalization_by_quarter": normalization}


# ------------------------------------------------------------------------ sky


def model_shares(record):
    """{quarter: production's share model before its cap at 1}."""
    expected = expected_flux(record["g_mag"], record["bp_rp"])
    out = {}
    for q, v in record["quarters"].items():
        level, capture, inside = v.get("level"), v.get("FLFRCSAP"), v.get("PSFFRAC")
        known = all(
            x is not None and math.isfinite(x) for x in (level, capture, inside)
        )
        if expected is None or not known or level <= 0:
            out[int(q)] = 1.0
        else:
            out[int(q)] = record["scale"] * capture * inside * expected / level
    return out


def sky(source_id, record, plan):
    """{quarter: the star's true share of the quarter's SAP}, keyed by source."""
    s = plan["sky"]
    rng = sb.rng_for("sap-sky", source_id)
    curve = rng.normal(0, s["curve_sd"])
    season = rng.normal(0, s["season_sd"], 4)
    quarter = rng.normal(0, s["quarter_sd"], QUARTERS)
    return {
        q: min(1.0, m * math.exp(curve + season[q % 4] + quarter[q]))
        for q, m in model_shares(record).items()
    }


def per_cadence(quarter, by_quarter, default=1.0):
    table = np.full(QUARTERS, default)
    for q, v in by_quarter.items():
        table[int(q)] = v
    q = np.asarray(quarter, np.int64)
    return np.where(
        (q >= 0) & (q < QUARTERS), table[np.clip(q, 0, QUARTERS - 1)], default
    )


def ratio(true, prod):
    """What survives decrowding of a signal on the star: true share / modelled share."""
    return np.divide(true, prod, out=np.ones(len(true)), where=prod > 0)


def blend_shares(source_id, true, plan, dilution, share):
    """{quarter: a blend's share}: `dilution` of the foreign light, scattered by season and quarter
    as much as at the curve's mean modelled `share`."""
    s = plan["blend_sky"]
    rng = sb.rng_for("sap-blend-sky", source_id)
    season = rng.normal(0, 1, 4) * float(
        np.interp(share, s["share_knots"], s["season_sd"])
    )
    quarter = rng.normal(0, 1, QUARTERS) * float(
        np.interp(share, s["share_knots"], s["quarter_sd"])
    )
    return {
        q: min(1 - t, dilution * (1 - t) * math.exp(season[q % 4] + quarter[q]))
        for q, t in true.items()
    }


# ---------------------------------------------------------------- injection


def planet_model(time, body):
    return transit_flux(time, sb.EXPOSURE_DAYS, body, body["epoch_bkjd"])


def binary_model(time, body):
    return binary_flux(time, sb.EXPOSURE_DAYS, body, body["epoch_bkjd"])


def injected(c, factor, flat=None):
    """The host's raw stitched SAP times `factor` (native order), prepared; `flat` added after."""
    arrays = c["arrays"] | {"flux": c["arrays"]["flux"] * factor}
    prepared, _, metadata = prepare_sap(c["base"], arrays, c["provenance"])
    if flat is not None:
        prepared, metadata = with_flat(prepared, metadata, flat)
    return prepared, metadata


def star_signals(c, bodies, model_of, share=None):
    """`bodies` on the star (or on a blend with per-cadence `share`), and each body's statistics."""
    time = c["arrays"]["time"]
    share = c["true"] if share is None else share
    models = [model_of(time, body) for body in bodies]
    total = np.prod(models, axis=0)
    factor = 1 + share * (total - 1)
    arrays, metadata = injected(c, factor)
    order = c["clean"]["native_index"]
    fraction = ratio(share, c["prod"])[order]
    stats = []
    for body, model in zip(bodies, models, strict=True):
        alone = arrays if len(bodies) == 1 else injected(c, 1 + share * (model - 1))[0]
        change = np.nan_to_num(alone["flux"] - c["clean"]["flux"])
        stats.append(
            sb.signal_statistics(
                c["clean"], change, model[order], body, c["features"], fraction
            )
        )
    return arrays, metadata, stats, factor


def signal_record(body, kind, stats, extra=None):
    return {
        "kind": kind,
        "period_days": body["period_days"],
        "epoch_bkjd": body["epoch_bkjd"],
        "duration_days": body["duration_days"],
        **{
            k: v
            for k, v in body.items()
            if k not in ("kind", "period_days", "epoch_bkjd", "duration_days")
        },
        "limb_darkening_law": "nonlinear",
        **(extra or {}),
        **stats,
    }


# --------------------------------------------------------------------- makers


def make_original(c, kind):
    return (
        c["clean"],
        c["metadata"],
        {"scope": "Uninjected lane light curve; may hold real signals"},
    )


def make_transformed(c, kind):
    transform = "inverted" if kind.startswith("control_inverted") else "block_scrambled"
    seed = int(sb.keyed(kind, c["host"]["source_id"])[:16], 16)
    control = sb.transformed_control(
        c["clean"], c["metadata"], transform, seed, c["plan"]["scramble_block_cadences"]
    )
    truth = {"transformation": transform, "seed": seed}
    if kind in c["job"].get("inverted_from", {}):
        truth["inverted_from"] = c["job"]["inverted_from"][kind]
    return control, c["metadata"], truth


@lru_cache(maxsize=1)
def psf_noise_by_g():
    """PSF Flat sample lane hosts' noise ladder over their star share, by half-magnitude of G."""
    cases = pd.read_parquet(PSF_SAMPLE / "cases.parquet",
                            columns=["source_id", "kind", "role", "g_mag", "star_flux_fraction"])  # fmt: skip
    hosts = cases[(cases.kind == "control_original") & (cases.role == "lane")]
    feats = pd.read_parquet(PSF_SAMPLE / "host-features.parquet")
    d = hosts.drop_duplicates("source_id").merge(
        feats.drop_duplicates("source_id"), on="source_id"
    )
    d = d[(d.star_flux_fraction > 0) & d.g_mag.notna()]
    edges = np.arange(8.0, 21.01, 0.5)
    group = np.digitize(d.g_mag, edges)
    counts = pd.Series(group).value_counts()
    table = {
        col: (d[col] / d.star_flux_fraction).groupby(group).median()
        for col in ("cdpp_1h_ppm", "cdpp_3h_ppm", "cdpp_6h_ppm", "cdpp_12h_ppm")
    }
    table["usable_days"] = (d.duty_cycle * d.baseline_days).groupby(group).median()
    return edges, table, np.sort(counts[counts >= 30].index.to_numpy())


def psf_reference(features, metadata, g_mag):
    """`features` and `metadata` with the noise ladder over its share and the usable days a
    PSF Flat lane host of G `g_mag` has."""
    edges, table, populated = psf_noise_by_g()
    k = np.digitize(g_mag, edges)
    k = populated[np.argmin(np.abs(populated - k))]
    ladder = {col: float(v[k]) for col, v in table.items() if col != "usable_days"}
    days = float(table["usable_days"][k])
    return dict(features) | ladder | {"duty_cycle": 1.0}, dict(metadata) | {
        "baseline_days": days
    }


def make_planet(c, kind):
    host, plan = c["host"], c["plan"]
    index = c["planet_index"] = c.get("planet_index", -1) + 1
    features, metadata = c["features"], c["metadata"]
    share = host["star_light"]["true_over_model"]
    reference = (
        c["job"]["part"] == "sap_only"
        and host.get("g_mag") is not None
        and index == plan.get("sap_only_reference_draw")
    )
    deep = None
    if reference:
        (features, metadata), share = (
            psf_reference(features, metadata, host["g_mag"]),
            1.0,
        )
    elif c["job"]["part"] == "sap_only":
        deep = plan.get("deep_proposal")
    planets, selection = sb.draw_system(
        host["truth"], features, metadata, c["rng"], plan, share, deep
    )
    if deep:
        selection["deep_proposal"] = deep
    if reference:
        selection["noise_reference"] = "psf_flat_sample_lane_hosts_at_g"
    weight = (
        host["host_weight"] / host["planet_draws"]
        * selection["boosted_rate"] / selection["boost"]
    )  # fmt: skip
    if (host.get("hz") or {}).get("stratum") and sb.in_hz_box(
        planets[0], host["truth"], plan["hz_panel"]
    ):
        selection["in_panel_box"] = True
        weight = 0.0
    arrays, metadata, stats, factor = star_signals(c, planets, planet_model)
    signals = [
        signal_record(body, "planet", s, {"population_weight": weight})
        | sb.detectability(body, s, host["catalogue_stellar"])
        for body, s in zip(planets, stats, strict=True)
    ]
    c.setdefault("planet_pair", (factor, signals))
    return arrays, metadata, {"signals": signals, "selection": selection,
                              "system_size": len(planets)}  # fmt: skip


def make_hz_planet(c, kind):
    host, panel = c["host"], c["plan"]["hz_panel"]
    index = c["hz_index"] = c.get("hz_index", -1) + 1
    rng = sb.rng_for("sap-hz", host["source_id"], index)
    planets, selection = sb.hz_system(host["truth"], rng, panel, c["metadata"])
    weight = host["host_weight"] / panel["cases_per_host"] * selection["box_rate"]
    arrays, metadata, stats, _ = star_signals(c, planets, planet_model)
    signals = [
        signal_record(body, "planet", s, {"population_weight": weight})
        | sb.detectability(body, s, host["catalogue_stellar"])
        for body, s in zip(planets, stats, strict=True)
    ]
    scope = (
        "Small planet in the conservative habitable zone of a quiet K or M SAP-only host "
        "(habitable-zone stratum, drawn in the zone)"
    )
    return arrays, metadata, {"signals": signals, "selection": selection | host["hz_selection"],
                              "system_size": len(planets), "scope": scope}  # fmt: skip


def draw_binary(c, rng, dilution):
    truth = c["host"]["truth"]
    ld = pop.limb_darkening(truth["teff"], truth["logg"], sb.ld_interpolators(), rng)
    for _ in range(50):
        binary = pop.eclipsing_binary(truth, ld, rng, sb.eb_periods(), dilution)
        if binary is not None:
            break
    require(binary is not None, "No physical binary drawn")
    binary["epoch_bkjd"] = float(
        c["metadata"]["first_valid_bkjd"] + rng.uniform(0, binary["period_days"])
    )
    return binary


def make_binary(c, kind):
    """An eclipsing binary on the host, diluted by the host's true share."""
    binary = draw_binary(c, c["rng"], 1.0)
    arrays, metadata, (stats,), _ = star_signals(c, [binary], binary_model)
    signal = signal_record(binary, binary["kind"], stats,
                           {"expected_disposition": "false_positive"})  # fmt: skip
    return arrays, metadata, {"signals": [signal]}


def make_blend(c, kind):
    """A background binary taking a share of the aperture's foreign light, varying by season."""
    host, plan = c["host"], c["plan"]
    clean = c["clean"]
    order, usable = clean["native_index"], clean["mask"]
    foreign = float(np.mean(1 - c["true"][order][usable]))
    if foreign < plan["blend_min_foreign_light"]:
        return None
    rng = sb.rng_for("sap-blend", host["source_id"])
    low, high = plan["blend_dilution_range"]
    mean_share = float(
        math.exp(rng.uniform(math.log(low), math.log(min(high, foreign))))
    )
    beta = blend_shares(host["source_id"], c["true_by_quarter"], plan, mean_share / foreign,
                        host["star_light"]["fraction"])  # fmt: skip
    binary = draw_binary(c, rng, mean_share)
    share = per_cadence(c["arrays"]["quarter"], beta, 0.0)
    body = binary | {"dilution": 1.0}
    arrays, metadata, (stats,), _ = star_signals(c, [body], binary_model, share)
    signal = signal_record(binary, binary["kind"], stats, {
        "expected_disposition": "false_positive",
        "blend_mean_share": mean_share,
        "blend_foreign_light": foreign,
        "blend_share_by_quarter": {str(q): v for q, v in sorted(beta.items())},
    })  # fmt: skip
    scope = (
        "Background eclipsing binary in the SAP aperture: its share of the quarter's light "
        "follows the quarter's foreign light; production decrowding deepens it as if on the star"
    )
    truth = {"signals": [signal], "scope": scope}
    if c.get("counterpart"):
        # PSF Flat keeps r of the decrowded SAP depth, r drawn from real blends; at most the
        # binary's share of the star's and its own light.
        res = plan["blend_psf_residual"]
        u = sb.rng_for("sap-blend-psf", host["source_id"]).random()
        r = float(np.interp(u, res["q"], res["r"]))
        b, t = share[order][usable], c["true"][order][usable]
        decrowded = float(np.mean(ratio(share, c["prod"])[order][usable]))
        cap = float(np.mean(b / (b + t)))
        record = {"paired_case": c["counterpart"]["mate"], "blend": {
            "binary": body, "residual_ratio": r, "decrowded_share": decrowded,
            "share": float(np.clip(r * decrowded, -cap, cap)), "cap": cap}}  # fmt: skip
        truth["psf_flat_counterpart"] = save_counterpart(c, record)
    return arrays, metadata, truth


def make_artifact_copy(c, kind):
    """A copy of the host's original or first planet case carrying one SAP-measured artifact class."""
    name = kind.removeprefix("artifact_")
    host, clean, features = c["host"], c["clean"], c["features"]
    rng = sb.rng_for("sap-artifact", host["source_id"], name)
    noise = {"point": features["point_noise_ppm"] / 1e6,
             "bin_noise": features["cdpp_3h_ppm"] / 1e6,
             "day_noise": features["cdpp_12h_ppm"] / 1e6}  # fmt: skip
    # On a PSF Flat lane host the donor is a source measured in both censuses, so the
    # counterpart can carry the same star's PSF Flat instances (sensitivity drops: the same).
    paired_donor = c.get("counterpart") and name != "sensitivity_drops"
    m = lane_pairs()[0] if paired_donor else sap_models()
    made = artifacts.artifact(name, clean, noise, rng, m)
    if made is None:
        return None
    flat, raw_factor, truth = made
    paired = c["job"]["artifact_pairs"][kind]
    factor, signals = np.ones(len(clean["time"])), []
    if paired == "synthetic_planet":
        if "planet_pair" not in c:
            return None
        factor, signals = c["planet_pair"]
    native = np.ones(len(clean["time"]))
    native[clean["native_index"]] = raw_factor
    arrays, metadata = injected(c, factor * native, flat)
    truth |= {
        "models": MODELS.name,
        "paired_kind": paired,
        # On a PSF Flat lane host the pair is a twin, under PSF Flat's case ID.
        "paired_case": sb.keyed(
            "sap-case" if c["job"]["part"] == "sap_only" else "case",
            paired,
            host["source_id"],
            0,
        )[:24],
    }
    scope = (
        "Copy of the paired case with one SAP-measured artifact class added; any candidate "
        "not matching a planet signal or known signal is an artifact"
    )
    record = {"signals": signals, "artifact": truth, "scope": scope}
    if c.get("counterpart"):
        record["psf_flat_counterpart"] = save_counterpart(c, {
            "paired_case": c["counterpart"]["mate"],
            "artifact": psf_flat_artifact(name, truth, c["counterpart"]["case_id"]),
        })  # fmt: skip
    return arrays, metadata, record


def make_artifact(c, kind):
    truth = {
        "artifact": c["job"]["artifact"],
        "scope": "Uninjected SAP light curve chosen for dips at the field-wide artifact epochs "
        "the production mask leaves; any candidate is an artifact unless it matches a known signal",
    }
    return c["clean"], c["metadata"], truth


def make_real(c, kind):
    context = {"prepared": c["clean"], "metadata": c["metadata"], "features": c["features"],
               "host": c["host"], "job": c["job"]}  # fmt: skip
    return sb.make_real(context, kind)


MAKERS = {
    "control_original": make_original,
    "control_inverted": make_transformed,
    "control_scrambled": make_transformed,
    "control_artifact": make_artifact,
    "synthetic_planet": make_planet,
    "hz_planet": make_hz_planet,
    "synthetic_binary": make_binary,
    "synthetic_blend": make_blend,
    "contamination": make_real,
    "known_planet": make_real,
    "validated_boi": make_real,
    "real_binary": make_real,
    "control_inverted_binary": make_transformed,
    "control_inverted_flare": make_transformed,
    **{f"artifact_{name}": make_artifact_copy for name in artifacts.CLASSES},
}


def twin_case(c, case):
    """A PSF Flat sample case on SAP: its truth, re-measured on SAP."""
    truth = read(case["truth"])
    kind = case["kind"]
    record = {
        k: v
        for k, v in truth.items()
        if k not in ("host", "signals", "diagnostics", "prepared")
    }
    signals = []
    arrays, metadata = c["clean"], c["metadata"]
    if kind in ("control_inverted", "control_scrambled"):
        transform = "inverted" if kind == "control_inverted" else "block_scrambled"
        arrays = sb.transformed_control(
            c["clean"], c["metadata"], transform, truth["seed"],
            c["plan"]["scramble_block_cadences"],
        )  # fmt: skip
    elif kind in STAR_SIGNALS:
        bodies = [dict(s) for s in truth["signals"]]
        model_of = binary_model if kind == "synthetic_binary" else planet_model
        arrays, metadata, stats, factor = star_signals(c, bodies, model_of)
        signals = [old | new for old, new in zip(truth["signals"], stats, strict=True)]
        if kind != "synthetic_binary":
            signals = [
                s | sb.detectability(s, s, c["host"]["catalogue_stellar"])
                for s in signals
            ]
        if kind == "synthetic_planet" and int(case["index"]) == 0:
            c["planet_pair"] = (factor, signals)
    elif kind in REAL:
        c["job"] = c["job"] | {
            "signals": truth["signals"],
            "scope": truth.get("scope", ""),
        }
        arrays, metadata, made = make_real(c, kind)
        signals = [
            old | new
            for old, new in zip(truth["signals"], made["signals"], strict=True)
        ]
    return (
        arrays,
        metadata,
        record | {"signals": signals, "psf_flat_twin": case["case_id"]},
    )


# ----------------------------------------------------------------------- hosts


def star_light(host, metadata, c):
    order, usable = c["clean"]["native_index"], c["clean"]["mask"]
    prod, true = c["prod"][order][usable], c["true"][order][usable]
    return {
        "kepler_band_mag": None if host.get("g_mag") is None
        else kepler_band_mag(host["g_mag"], host.get("bp_rp")),
        "expected_flux": expected_flux(host.get("g_mag"), host.get("bp_rp")),
        "fraction_by_quarter": metadata["star_share_by_quarter"],
        "fraction": float(np.mean(prod)),
        "true_fraction_by_quarter": {
            q: c["true_by_quarter"][int(q)] for q in metadata["star_share_by_quarter"]
        },
        "true_fraction": float(np.mean(true)),
        "true_over_model": float(np.mean(ratio(true, prod))),
    }  # fmt: skip


def hz_expectation(star, features, survive):
    """A mid-zone Earth on a decrowded SAP curve, `survive` of its depth kept."""
    middle = math.sqrt(math.prod(sb.hz_edges_au(star)))
    period = sb.orbital_period(middle, star["mass_solar"])
    rs_au = star["radius_solar"] * pop.R_SUN / sb.AU
    duration = period / math.pi * math.asin(min(1.0, rs_au / middle))
    k = pop.R_EARTH / (star["radius_solar"] * pop.R_SUN)
    events = features["duty_cycle"] * features["baseline_days"] / period
    snr = (
        survive * float(pop.approximate_depth(k, 0.0))
        / float(sb.cdpp_at(features, duration * 24)) * math.sqrt(events)
    )  # fmt: skip
    return {"mid_period_days": period, "expected_snr_earth": snr}


def host_hz(host, features, panel):
    if host.get("population") not in panel["classes"] or "duty_cycle" not in features:
        return None
    e = hz_expectation(
        host["catalogue_stellar"], features, host["star_light"]["true_over_model"]
    )
    return e | {"stratum": sb.in_hz_stratum(host["population"], e, panel)}


def load_host(job):
    """The host's SAP, prepared, with its sky and the host record the makers use."""
    host, plan = dict(job["host"]), job["plan"]
    arrays, provenance = sap_arrays(host["source_id"], job.get("fits"))
    if "base" in job:
        base = job["base"]
    else:
        base = base_metadata(
            host,
            pop.catalogue_stellar(host.get("teff_gspphot"), host.get("logg_gspphot")),
        )
    clean, raw, metadata = prepare_sap(base, arrays, provenance)
    features = array_features(clean, raw)
    true_by_quarter = sky(str(host["source_id"]), provenance["star_share"], plan)
    c = {
        "job": job, "plan": plan, "base": base, "arrays": arrays, "provenance": provenance,
        "clean": clean, "raw": raw, "metadata": metadata, "features": features,
        "prod": np.asarray(arrays["star_share"], float),
        "true": per_cadence(arrays["quarter"], true_by_quarter),
        "true_by_quarter": true_by_quarter,
        "rng": sb.rng_for("sap-host", host["source_id"], job.get("role", "lane")),
    }  # fmt: skip
    if "truth" not in host:
        host["catalogue_stellar"] = base["stellar"]
        host["truth"] = pop.true_host(
            host["catalogue_stellar"], c["rng"], host.get("g_mag")
        )
    host["features"] = features
    if job["part"] != "twin":
        host["planet_draws"] = job.get("kinds", []).count("synthetic_planet")
    host["star_light"] = star_light(host, metadata, c)
    if job.get("part") == "sap_only":
        host["hz"] = host_hz(host, features, plan["hz_panel"])
        if job.get("role") == "hz-panel":
            host["hz"] = (host["hz"] or {}) | {"stratum": True}
    c["host"] = host
    return c


def save(
    out, case_id, kind, c, arrays, metadata, truth, role, artifact_pair, cross_lane
):
    host = c["host"]
    folder = Path(out) / "light-curves" / case_id
    folder.mkdir(parents=True)
    save_packet(
        folder, arrays, metadata | {"case_id": case_id, "calibration_case": True}
    )
    record = {
        "case_id": case_id, "kind": kind, "lane": VIEW, "source_id": host["source_id"],
        "prepared": str(folder), "partition": host["partition"], "family": host["family"],
        "host": host, "signals": [], "known_signals": host.get("known_signals", []),
        "sky": {"key": f"sap-sky|{host['source_id']}", **c["plan"]["sky"],
                "true_share_by_quarter": {str(q): v for q, v in sorted(c["true_by_quarter"].items())}},
        **truth,
    }  # fmt: skip
    record["diagnostics"] = {
        "three_event_coverage": any(
            s.get("three_event_coverage") for s in record["signals"]
        )
        or None
    }
    path = Path(out) / "truth" / f"{case_id}.json"
    write(path, record)
    light = host["star_light"]
    # A PSF Flat lane host's own SAP cases (blends, artifact copies) are not twins.
    part = c["job"]["part"]
    if part == "twin" and not truth.get("psf_flat_twin"):
        part = "psf_flat_lane"
    return {
        "case_id": case_id, "kind": kind, "source_id": host["source_id"],
        "partition": host["partition"], "family": host["family"],
        "population": host.get("population"), "g_mag": host.get("g_mag"),
        "bp_rp": host.get("bp_rp"), "star_flux_fraction": light["fraction"],
        "true_star_flux_fraction": light["true_fraction"],
        "host_weight": host.get("host_weight"),
        "hz_stratum": bool((host.get("hz") or {}).get("stratum")),
        "n_signals": len(record["signals"]), "prepared": str(folder), "truth": str(path),
        "truth_sha256": digest(path), "packet_sha256": digest(folder / "packet.json"),
        "stored_cadences": metadata["stored_cadences"],
        "usable_cadences": metadata["usable_cadences"], "role": role,
        "artifact_pair": artifact_pair, "part": part,
        "psf_flat_twin": truth.get("psf_flat_twin"), "cross_lane": cross_lane,
    }  # fmt: skip


# ------------------------------------------------------- PSF Flat counterparts


def restricted(m, rows):
    """Artifact models `m` with every class but sensitivity drops kept to donors `rows`."""
    out = dict(m)
    for name in artifacts.CLASSES:
        if name != "sensitivity_drops":
            keep = np.isin(m[f"{name}_rows"], list(rows))
            out[name] = m[name][keep].reset_index(drop=True)
            out[f"{name}_rows"] = m[f"{name}_rows"][keep]
    return out


@lru_cache(maxsize=1)
def lane_pairs():
    """Donors measured in both artifact censuses: SAP models kept to them, PSF Flat models
    kept to them, and {SAP census row: PSF Flat census row}."""
    sap, psf = sap_models(), artifacts.models(str(PSF_MODELS))
    s = sap["donors"].set_index(sap["donors"].source_id.astype(str)).row
    p = psf["donors"].set_index(psf["donors"].source_id.astype(str)).row
    common = s.index.intersection(p.index)
    rows = dict(zip(s[common].astype(int), p[common].astype(int), strict=True))
    return restricted(sap, set(rows)), restricted(psf, set(rows.values())), rows


def instance_key(name, event):
    """The cadences a rolling-band run covers; a gap ramp's edge and side."""
    if name == "rolling_band":
        start = int(event["start"])
        return set(range(start, start + int(event["length"])))
    return {(int(event["edge"]), event["side"])}


def psf_flat_artifact(name, sap_truth, case_id):
    """The SAP copy's donor's own PSF Flat instances of class `name`, as replayable events.

    A PSF Flat instance matching one the SAP copy kept is kept, one matching an instance the
    copy dropped is dropped, the rest are kept at PSF Flat's own rate. A sensitivity drop
    scales the detector's raw flux, so the counterpart takes the copy's own drops.
    """
    sap_m, psf_m, rows = lane_pairs()
    if name == "sensitivity_drops":
        return {"class": name, "donor_row": None, "events": sap_truth["events"],
                "sap_donor_row": sap_truth["donor_row"]}  # fmt: skip
    donor, events = rows[int(sap_truth["donor_row"])], []
    if name in ("rolling_band", "gap_ramps"):
        kept = set().union(*(instance_key(name, e) for e in sap_truth["events"]))
        theirs = artifacts.of_donor(name, int(sap_truth["donor_row"]), sap_m)
        every = set().union(*(instance_key(name, e) for e in theirs.to_dict("records")))
        share = psf_m["mission"]["excess"][name]["keep_share"]
        rng = sb.rng_for("sap-psf-artifact", case_id)
        table = artifacts.of_donor(name, donor, psf_m).drop(columns="row")
        for e in table.to_dict("records"):
            k = instance_key(name, e)
            if bool(k & kept) if k & every else rng.random() < share:
                events.append(e)
    source = psf_m["donors"].set_index("row").source_id.get(donor)
    return {"class": name, "donor_row": donor, "donor_source_id": str(source), "events": events,
            "sap_donor_row": sap_truth["donor_row"]}  # fmt: skip


def psf_flat_copy(record):
    """A PSF Flat counterpart rebuilt from its record: the PSF Flat sample's case
    `paired_case`, rebuilt as that sample built it, plus a blend's residual or the SAP
    copy's donor's own PSF Flat artifact."""
    truth = read(PSF_SAMPLE / "truth" / f"{record['paired_case']}.json")
    packet = read(PSF_SAMPLE / "light-curves" / record["paired_case"] / "packet.json")
    provenance = packet["provenance"]
    if "kbonus_fits" in provenance:
        arrays, _ = sb.fits_arrays(sb.registered_fits(provenance))
    else:
        arrays, provenance = sb.lc2_arrays(truth["source_id"])
    prepared, raw, base = sb.prepare(
        arrays, truth["host"], packet["stellar"], provenance
    )
    time = prepared["time"]
    model = np.ones(len(time))
    for s in truth["signals"]:
        model *= (planet_model if s["kind"] == "planet" else binary_model)(time, s)
    fraction = sb.star_fraction(
        prepared["quarter"], truth["host"]["star_light"]["fraction_by_quarter"]
    )
    flat = raw_factor = None
    if "blend" in record:
        require(not truth["signals"], "A blend's counterpart is its host's original")
        model = binary_model(time, record["blend"]["binary"])
        fraction = np.full(len(time), record["blend"]["share"])
    if "artifact" in record:
        flat, raw_factor = artifacts.replay(
            record["artifact"], prepared, lane_pairs()[1]
        )
    arrays, metadata, _ = sb.with_signal(
        prepared, base, raw, model, fraction, raw_factor, flat
    )
    return arrays, metadata | {"calibration_counterpart": record["paired_case"]}


def save_counterpart(c, record):
    """psf-flat/<case ID>: the case's PSF Flat counterpart; its record with path and digest."""
    arrays, metadata = psf_flat_copy(record)
    folder = Path(c["job"]["out"]) / "psf-flat" / c["counterpart"]["case_id"]
    folder.mkdir(parents=True)
    save_packet(folder, arrays, metadata)
    return record | {
        "prepared": str(folder),
        "packet_sha256": digest(folder / "packet.json"),
    }


def build_host(job):
    """All cases of one host; exceptions are returned, not raised."""
    try:
        return _build_host(job)
    except Exception as error:
        return {
            "source_id": job["host"]["source_id"],
            "error": f"{type(error).__name__}: {error}",
        }


def psf_counterpart(job, out):
    """The source's PSF Flat curve, prepared as the PSF Flat campaign prepares it."""
    host = job["host"]
    arrays, provenance = sb.lc2_arrays(host["source_id"])
    stellar = pop.catalogue_stellar(host.get("teff_gspphot"), host.get("logg_gspphot"))
    prepared, _, metadata = sb.prepare(arrays, host, stellar, provenance)
    folder = Path(out) / "psf-flat" / str(host["source_id"])
    folder.mkdir(parents=True)
    save_packet(folder, prepared, metadata)
    return str(folder)


def inverted_counterpart(prepared, out, case_id, seed, plan):
    """psf-flat/<case ID>: the source's PSF Flat counterpart inverted as its SAP case is, so
    the other lane dips where SAP dips."""
    arrays, metadata = load_packet(prepared)
    arrays = sb.transformed_control(
        arrays, metadata, "inverted", seed, plan["scramble_block_cadences"]
    )
    folder = Path(out) / "psf-flat" / case_id
    folder.mkdir(parents=True)
    save_packet(folder, arrays, metadata | {"calibration_transformation": "inverted"})
    return str(folder)


def fits_counterpart(job, out):
    """A Kepler target's own PSF Flat from its KBonus file, prepared as the PSF Flat sample
    prepares it; None where the file holds no finite PSF Flat flux."""
    host = job["host"]
    arrays, _ = sb.fits_arrays(job["fits"])
    if not np.isfinite(arrays["flux"]).any():
        return None
    stellar = pop.catalogue_stellar(host.get("teff_gspphot"), host.get("logg_gspphot"))
    provenance = {"kbonus_fits": receipt(job["fits"])}
    prepared, _, metadata = sb.prepare(arrays, host, stellar, provenance)
    folder = Path(out) / "psf-flat" / str(host["source_id"])
    folder.mkdir(parents=True)
    save_packet(folder, prepared, metadata)
    return str(folder)


def _build_host(job):
    c = load_host(job)
    out = job["out"]
    rows, flats, failures = [], [], []
    psf = job.get("psf_prepared", {})
    if job["part"] == "known_planet_extra":
        counterpart = fits_counterpart(job, out)
        job["part"] = "sap_only" if counterpart is None else "psf_flat_lane"
    elif job["part"] == "psf_flat_lane":
        counterpart = psf_counterpart(job, out)
    else:
        counterpart = None

    def keep(row, truth):
        rows.append(row)
        flats.extend({"case_id": row["case_id"], "case_kind": row["kind"],
                      "source_id": row["source_id"], **sb.flat_signal(s)}
                     for s in truth.get("signals", []))  # fmt: skip

    for case in job.get("twins", []):
        try:
            arrays, metadata, truth = twin_case(c, case)
            keep(save(out, case["case_id"], case["kind"], c, arrays, metadata, truth,
                      case["role"], None, case["prepared"]), truth)  # fmt: skip
        except Exception as error:
            failures.append({"case_id": case["case_id"], "kind": case["kind"],
                             "error": f"{type(error).__name__}: {error}"})  # fmt: skip
    seen = {}
    for kind in job.get("kinds", []):
        index = seen[kind] = seen.get(kind, -1) + 1
        # SAP's own cases are keyed apart from PSF Flat's: a case ID names one case in both
        # samples only for a twin.
        source = c["host"]["source_id"]
        case_id = sb.keyed("sap-case", kind, source, index)[:24]
        pair = (
            job.get("artifact_pairs", {}).get(kind)
            if kind.startswith("artifact_")
            else None
        )
        mate = sb.keyed("case", pair or "control_original", source, 0)[:24]
        # On a PSF Flat lane host a blend or artifact copy builds its own PSF Flat counterpart.
        modelled = bool(psf) and (
            kind == "synthetic_blend" or kind.startswith("artifact_")
        )
        c["counterpart"] = {"case_id": case_id, "mate": mate} if modelled else None
        made = MAKERS[kind](c, kind)
        if made is None:
            continue
        arrays, metadata, truth = made
        if modelled:
            cross = truth["psf_flat_counterpart"]["prepared"]
        else:
            cross = psf[mate] if psf else counterpart
        if cross and kind.startswith("control_inverted"):
            cross = inverted_counterpart(cross, out, case_id, truth["seed"], c["plan"])
        keep(save(out, case_id, kind, c, arrays, metadata, truth,
                  job.get("role", "lane"), pair, cross), truth)  # fmt: skip
    return {"source_id": c["host"]["source_id"], "rows": rows, "signals": flats,
            "features": c["features"], "failures": failures}  # fmt: skip


# ------------------------------------------------------------------------ jobs


def lane_frame():
    frame = lane(VIEW)
    frame["population"] = [
        pop.stellar_class(t, g)
        for t, g in zip(frame.teff_gspphot, frame.logg_gspphot, strict=True)
    ]
    return frame


def psf_lane_jobs(frame, plan, out):
    """Twin jobs, one per PSF Flat sample host, plus that host's SAP blends and artifacts."""
    psf_plan = read(PSF_SAMPLE / "plan.json")
    psf_frame = frame[frame.finite_psf_flat_kbonus > 0]
    extra = {}
    for job in sb.lane_jobs(
        psf_frame, {k: psf_plan.get(k, v) for k, v in sb.PLAN.items()}, out, {}
    ):
        kinds = [
            k
            for k in job["kinds"]
            if k == "synthetic_blend" or k.startswith("artifact_")
        ]
        if kinds:
            extra[job["host"]["source_id"]] = (kinds, job.get("artifact_pair"))
    cases = read_cases(PSF_SAMPLE)
    blends = set(cases.source_id[cases.kind == "synthetic_blend"])
    require(blends <= {s for s, (k, _) in extra.items() if "synthetic_blend" in k},
            "PSF Flat lane jobs no longer reproduce the sample's blend candidates")  # fmt: skip
    built = cases[cases.kind.str.startswith("artifact_")].set_index("source_id")
    for source, (kinds, pair) in extra.items():
        for kind in kinds:
            if kind.startswith("artifact_") and source in built.index:
                require(set(built.loc[[source], "kind"]) == {kind}
                        and set(built.loc[[source], "artifact_pair"]) == {pair},
                        f"PSF Flat lane jobs no longer reproduce the sample at {source}")  # fmt: skip
    twins = cases[cases.kind.isin(TWINNED)].copy()
    twins["index"] = [
        next(i for i in range(8) if sb.keyed("case", k, s, i)[:24] == c)
        for c, k, s in zip(twins.case_id, twins.kind, twins.source_id, strict=True)
    ]
    prepared = {
        s: dict(zip(g.case_id, g.prepared)) for s, g in cases.groupby("source_id")
    }
    jobs = []
    for source, group in twins.groupby("source_id", sort=False):
        first = group.iloc[0]
        packet = read(Path(first.prepared) / "packet.json")
        truth = read(first.truth)
        provenance = packet["provenance"]
        kinds, pair = extra.get(source, ([], None))
        job = {
            "host": truth["host"], "out": str(out), "plan": plan, "part": "twin",
            "twins": group.to_dict("records"), "kinds": kinds,
            "artifact_pairs": {k: pair for k in kinds if k.startswith("artifact_")},
            "base": {k: v for k, v in packet.items() if k not in
                     ("arrays", "provenance", "case_id", "calibration_case")},
            "fits": sb.registered_fits(provenance),
            "role": first.role, "psf_prepared": prepared[source],
        }  # fmt: skip
        job["host"] = {
            k: v for k, v in job["host"].items() if k not in ("features", "star_light")
        }
        jobs.append(job)
    return jobs, set(cases.source_id) | set(extra)


def leak_pools(frame, plan):
    """Lane curves leaking each label's TPF-target signal on SAP, split by lane part."""
    leaks = pd.read_parquet(LEAKS)
    # The S/N squares the depth: a brightening is not a leaked dip.
    leaks = leaks[(leaks.snr > plan["contamination_min_snr"]) & (leaks.depth_ppm > 0)]
    taken = set(leaks[leaks.label == "eclipsing_binary"].source_id)
    fps = set(leaks[leaks.label == "koi_false_positive"].source_id) - taken
    planets = set(leaks[leaks.label == "koi_planet"].source_id) - taken - fps
    sap_only = set(frame[frame.finite_psf_flat_kbonus == 0].source_id)
    return {
        label: {"sap_only": len(s & sap_only), "psf_flat_lane": len(s - sap_only)}
        for label, s in (("eclipsing_binary", taken), ("koi_false_positive", fps),
                         ("koi_planet", planets))
    }  # fmt: skip


def leak_jobs(frame, plan, out, known, exclude):
    """SAP-only curves leaking their TPF target's signal on SAP, stratified in depth."""
    by_id = frame.set_index("source_id")
    rng = sb.rng_for("sap-contamination")
    leaks = pd.read_parquet(LEAKS)
    leaks = leaks[(leaks.snr > plan["contamination_min_snr"]) & (leaks.depth_ppm > 0)
                  & leaks.source_id.isin(by_id.index) & ~leaks.source_id.isin(exclude)]  # fmt: skip
    leaks = leaks.sort_values("snr", ascending=False)
    jobs, taken = [], set()
    for label, n in plan["sap_only"]["contamination"].items():
        pool = leaks[
            (leaks.label == label) & ~leaks.source_id.isin(taken)
        ].drop_duplicates("source_id")
        n = min(n, len(pool))
        if not n:
            continue
        strata = pd.qcut(
            np.log10(pool.depth_ppm.clip(lower=1)), 5, labels=False, duplicates="drop"
        )
        take = pool.groupby(strata, group_keys=False).apply(
            lambda g: g.sample(n=min(len(g), n // 5 + 1), random_state=int(rng.integers(2**31)))
        ).head(n)  # fmt: skip
        if len(take) < n:
            rest = pool[~pool.source_id.isin(take.source_id)]
            take = pd.concat(
                [
                    take,
                    rest.sample(n=n - len(take), random_state=int(rng.integers(2**31))),
                ]
            )
        for row in take.itertuples():
            taken.add(row.source_id)
            source = by_id.loc[row.source_id]
            host = sb.host_record(source.to_frame().T.assign(source_id=row.source_id).iloc[0]) | {
                "known_signals": known.get(str(row.source_id), []), "host_weight": None,
            }  # fmt: skip
            signal = {
                "kind": f"contamination_{label}", "period_days": float(row.period_days),
                "epoch_bkjd": float(row.epoch_bkjd), "duration_days": float(row.duration_days),
                "source_kic": int(row.target), "leak_depth_ppm": float(row.depth_ppm),
                "leak_snr": float(row.snr), "expected_disposition": "false_positive",
            }  # fmt: skip
            if label != "eclipsing_binary":
                signal |= {"koi": row.koi, "fp_flags": json.loads(row.fp_flags)}
            else:
                signal |= {
                    "morphology": None
                    if pd.isna(row.morphology)
                    else float(row.morphology)
                }
            jobs.append({
                "host": host, "kinds": ["contamination"], "signals": [signal], "out": str(out),
                "plan": plan, "part": "sap_only", "role": f"contamination-{label}",
                "scope": "Real KBonus SAP light curve showing its TPF target's signal (leakage); "
                "the signal is not on this source.",
            })  # fmt: skip
    return jobs


def artifact_control_jobs(frame, plan, out, known, exclude):
    """SAP census curves most affected by the field-wide artifacts the production mask leaves,
    the most affected of each lane part in its share of the lane."""
    m = sap_models()
    by_id = frame.set_index("source_id")
    donors = m["donors"].assign(excess=artifacts.unmasked_excess(m["donors"]))
    donors = donors[donors.point.notna() & ~donors.source_id.isin(exclude)]
    donors = donors.sort_values(["excess", "unmasked_active_dips"], ascending=False)
    sap_only = by_id.finite_psf_flat_kbonus.reindex(donors.source_id).to_numpy() == 0
    n = round(plan["artifact_controls"] * (frame.finite_psf_flat_kbonus == 0).mean())
    chosen = pd.concat(
        [
            donors[sap_only].head(n),
            donors[~sap_only].head(plan["artifact_controls"] - n),
        ]
    )
    jobs = []
    for row in chosen.itertuples():
        source = by_id.loc[row.source_id]
        host = sb.host_record(source.to_frame().T.assign(source_id=row.source_id).iloc[0]) | {
            "known_signals": known.get(str(row.source_id), []), "host_weight": None,
        }  # fmt: skip
        part = "sap_only" if source.finite_psf_flat_kbonus == 0 else "psf_flat_lane"
        jobs.append({
            "host": host, "kinds": ["control_artifact"], "out": str(out), "plan": plan,
            "part": part, "role": "artifact",
            "artifact": {"unmasked_active_dips": int(row.unmasked_active_dips),
                         "unmasked_active_bins": int(row.unmasked_active_bins),
                         "quiet_dips": int(row.quiet_dips), "quiet_bins": int(row.quiet_bins),
                         "excess_dips": float(row.excess)},
        })  # fmt: skip
    return jobs


def hz_census(frame, panel):
    """The SAP census's SAP-only K and M curves and their mid-zone Earths."""
    census = pd.read_parquet(CENSUS / "features.parquet")
    sap_only = set(frame[frame.finite_psf_flat_kbonus == 0].source_id)
    census = census[census.error.isna() & census.population.isin(panel["classes"])
                    & census.source_id.isin(sap_only)]  # fmt: skip
    rows = []
    for r in census.to_dict("records"):
        star = pop.catalogue_stellar(r["teff_gspphot"], r["logg_gspphot"])
        rows.append({"source_id": r["source_id"], "population": r["population"],
                     **hz_expectation(star, r, 1.0)})  # fmt: skip
    rows = pd.DataFrame(rows)
    return rows.assign(stratum=[sb.in_hz_stratum(r.population, r._asdict(), panel)
                                for r in rows.itertuples(index=False)])  # fmt: skip


def hz_jobs(frame, plan, out, known, exclude):
    """The SAP-only habitable-zone stratum's panel (every stratum curve in the census)."""
    panel = plan["hz_panel"]
    census = hz_census(frame, panel)
    sap_only = frame[frame.finite_psf_flat_kbonus == 0]
    counts = sap_only.population.value_counts()
    census_counts = pd.read_parquet(CENSUS / "features.parquet")
    census_counts = census_counts[
        census_counts.error.isna()
        & census_counts.source_id.isin(set(sap_only.source_id))
    ]
    census_counts = census_counts.population.value_counts()
    by_id = frame.set_index("source_id")
    jobs, sizes = [], {}
    for cls in panel["classes"]:
        group = census[census.population == cls]
        # Stratum share among the census's SAP-only curves of the class, over the lane's.
        sizes[cls] = float(
            counts.get(cls, 0) * group.stratum.sum() / max(census_counts.get(cls, 0), 1)
        )
        chosen = group[group.stratum & ~group.source_id.isin(exclude)]
        chosen = chosen.sort_values("expected_snr_earth", ascending=False)
        for rank, row in enumerate(chosen.itertuples(), 1):
            record = by_id.loc[[row.source_id]].assign(
                source_id=row.source_id, host_weight=sizes[cls] / len(chosen)
            )
            host = sb.host_record(record.iloc[0]) | {
                "known_signals": known.get(row.source_id, []),
                "hz_selection": {"panel_rank": rank, "expected_snr_earth": float(row.expected_snr_earth),
                                 "mid_period_days": float(row.mid_period_days)},
            }  # fmt: skip
            jobs.append({"host": host, "out": str(out), "plan": plan, "part": "sap_only",
                         "role": "hz-panel",
                         "kinds": ["control_original"] + ["hz_planet"] * panel["cases_per_host"]})  # fmt: skip
    return jobs, sizes


def known_planet_extra_jobs(plan, out):
    """Every confirmed Kepler planet system with a KBonus light curve that the PSF Flat sample
    left out; SAP-only where its file holds no PSF Flat (decided at build)."""
    cases = pd.read_parquet(PSF_SAMPLE / "cases.parquet", columns=["kind", "source_id"])
    taken = set(cases.source_id[cases.kind == "known_planet"].astype(str))
    jobs = sb.known_planet_jobs({"known_planet_hosts": 10**9}, out)
    jobs = [j for j in jobs if str(j["host"]["source_id"]) not in taken]
    for job in jobs:
        job["plan"], job["part"] = plan, "known_planet_extra"
        # The TPF's family, as its lane sources (which may show this target's leak) carry.
        family = str(job["host"]["kic"])
        job["host"] |= {"family": family, "partition": sb.partition(family)}
    return jobs


def by_source(frame):
    return frame.assign(source_id=frame.source_id.astype(str)).set_index("source_id")


def lane_host(by_id, source_id, known):
    source = by_id.loc[source_id]
    host = sb.host_record(source.to_frame().T.assign(source_id=source_id).iloc[0])
    part = "sap_only" if source.finite_psf_flat_kbonus == 0 else "psf_flat_lane"
    return host | {"known_signals": known.get(source_id, []), "host_weight": None}, part


def real_binary_jobs(frame, plan, out, known, exclude):
    """Gaia DR3 eclipsing binaries among the lane's own sources (`binaries`), on their own SAP
    at the ephemeris refined there; the first `inverted_binaries` (shuffled) also inverted."""
    rng = sb.rng_for("sap-real-binaries")
    low, high = plan["period_range_days"]
    d = pd.read_parquet(BINARIES)
    d = d[d.error.isna()] if "error" in d else d
    d = d[(d.depth_ppm > 0) & (d.snr >= plan["real_binary_min_snr"])
          & d.period_days.between(low, high) & ~d.source_id.isin({str(s) for s in exclude})]  # fmt: skip
    d = d.sample(
        n=min(plan["real_binaries"], len(d)), random_state=int(rng.integers(2**31))
    )
    by_id = by_source(frame)
    jobs = []
    for i, row in enumerate(d.itertuples()):
        host, part = lane_host(by_id, row.source_id, known)
        signal = {
            "kind": "real_eclipsing_binary", "period_days": float(row.period_days),
            "epoch_bkjd": float(row.epoch_bkjd), "duration_days": float(row.duration_days),
            "catalogue": "Gaia DR3 vari_eclipsing_binary", "gaia_period_days": float(row.gaia_period_days),
            "model_type": row.model_type, "measured_depth_ppm": float(row.depth_ppm),
            "measured_snr": float(row.snr), "expected_disposition": "false_positive",
        }  # fmt: skip
        kinds = ["real_binary"]
        if i < plan["inverted_binaries"]:
            kinds.append("control_inverted_binary")
        jobs.append({
            "host": host, "kinds": kinds, "signals": [signal], "out": str(out), "plan": plan,
            "part": part, "role": "real-binary",
            "inverted_from": {"control_inverted_binary": signal},
            "scope": "Real KBonus SAP light curve of a lane source that Gaia DR3 classes as an "
            "eclipsing binary.",
        })  # fmt: skip
    return jobs


def fold_power(t, f, freq, nbins):
    b = np.minimum((np.mod(t * freq, 1.0) * nbins).astype(int), nbins - 1)
    n = np.bincount(b, minlength=nbins)
    s = np.bincount(b, f - 1, minlength=nbins)
    ok = n > 0
    return float(np.sum(s[ok] ** 2 / n[ok]))


def refine_frequency(t, f, f0, ferr):
    """The fold-power peak near Gaia's frequency (as the dilution test on Gaia binaries)."""
    span = np.ptp(t)
    half = max(10 * ferr, 2e-4 * f0, 2e-5)
    coarse = np.arange(f0 - half, f0 + half, 0.02 / span)
    best = coarse[np.argmax([fold_power(t, f, x, 50) for x in coarse])]
    fine = np.arange(best - 0.02 / span, best + 0.02 / span, 0.002 / span)
    return float(fine[np.argmax([fold_power(t, f, x, 200) for x in fine])])


def primary_epoch(t, f, period):
    """Mid-time of the deepest bin of the fold (3-bin running mean), the first in the data."""
    nbins = int(min(800, max(50, period / sb.EXPOSURE_DAYS)))
    b = np.minimum((np.mod(t / period, 1.0) * nbins).astype(int), nbins - 1)
    n = np.bincount(b, minlength=nbins)
    mean = np.where(
        n >= 3, np.bincount(b, f, minlength=nbins) / np.maximum(n, 1), np.nan
    )
    smooth = np.nanmean(np.vstack([np.roll(mean, 1), mean, np.roll(mean, -1)]), axis=0)
    centre = (np.nanargmin(smooth) + 0.5) / nbins * period
    return float(centre + period * math.ceil((t[0] - centre) / period))


def gaia_binary_source(job):
    """One Gaia binary's ephemeris refined on its prepared SAP, with depth and S/N there."""
    source_id, row = job
    keep = {"source_id": source_id, "gaia_period_days": 1 / row["frequency"],
            "model_type": row["model_type"], "gaia_primary_depth": row["derived_primary_ecl_depth"]}  # fmt: skip
    try:
        arrays, provenance = sap_arrays(source_id)
        clean, raw, _ = prepare_sap({}, arrays, provenance)
        features = array_features(clean, raw)
    except Exception as error:
        return keep | {"error": f"{type(error).__name__}: {error}"}
    good = clean["mask"]
    if good.sum() < 1000:
        return keep | {"error": "Fewer than 1,000 usable cadences"}
    t, f = clean["time"][good], clean["flux"][good]
    period = 1 / refine_frequency(t, f, row["frequency"], row["frequency_error"])
    body = {"period_days": period, "epoch_bkjd": primary_epoch(t, f, period)}
    body["duration_days"] = sb.folded_duration(clean, body)
    depth = sb.measured_depth(clean, body)
    box = (
        np.abs(phase(clean["time"], period, body["epoch_bkjd"]))
        < body["duration_days"] / 2
    )
    none = np.zeros(len(clean["time"]))
    snr = (
        sb.information_snr(clean, none + depth, box, body, features)
        if depth is not None
        else None
    )
    return keep | body | {"depth_ppm": None if depth is None else 1e6 * depth, "snr": snr,
                          "n_in": int((box & good).sum()),
                          "point_noise_ppm": features.get("point_noise_ppm")}  # fmt: skip


def binaries(out=BINARIES, workers=8):
    """sap-gaia-binaries.parquet: Gaia DR3 eclipsing binaries among the lane's sources, each
    ephemeris refined on the source's own prepared SAP."""
    gaia = pd.read_csv(GAIA_BINARIES).drop_duplicates("source_id")
    frame = by_source(lane_frame())
    gaia = gaia[gaia.source_id.astype(str).isin(frame.index) & (gaia.frequency > 0)]
    jobs = [(str(r["source_id"]), r) for r in gaia.to_dict("records")]
    single_threaded()
    with ProcessPoolExecutor(workers, initializer=single_threaded) as pool:
        rows = list(pool.map(gaia_binary_source, jobs, chunksize=4))
    d = pd.DataFrame(rows)
    d["sap_only"] = frame.finite_psf_flat_kbonus.reindex(d.source_id).to_numpy() == 0
    d.to_parquet(out)
    return d


def flare_peaks(z):
    """Cadences of flare-shaped excursions of z: a peak over 5 after a cadence under 2, then
    three cadences over 3 that do not grow."""
    ok = (z > 5) & (np.r_[np.nan, z[:-1]] < 2)
    prev = z
    for k in range(1, 4):
        after = np.r_[z[k:], [np.nan] * k]
        ok &= (after > 3) & (after <= 1.2 * prev + 0.5)
        prev = after
    return np.flatnonzero(ok)


def flare_z(flux):
    """(cadences, z): residual of a 25-cadence running median over its 10-day running scatter,
    on the usable cadences of a mission-grid curve."""
    at = np.flatnonzero(np.isfinite(flux))
    x = pd.Series(np.asarray(flux, float)[at])
    r = (x - x.rolling(25, center=True, min_periods=9).median()).to_numpy()
    spread = pd.Series(np.abs(r - np.nanmedian(r)))
    local = (
        1.4826 * spread.rolling(481, center=True, min_periods=100).median().to_numpy()
    )
    return at, r / np.where(local > 0, local, np.nan)


def events(peaks):
    return int(len(peaks) and 1 + np.sum(np.diff(peaks) >= 6))


def census_peaks(job):
    start, stop, rows = job
    flux = census_matrices(CENSUS, rows)[0]
    out = []
    for row in range(start, stop):
        at, z = flare_z(flux[row])
        if len(at) >= 1000:
            out.append((row, at[flare_peaks(z)], at[flare_peaks(-z)], len(at)))
    return out


def red_peaks(job):
    """One lane source's SAP on the mission grid, as the census grids it."""
    source_id, veto = job
    try:
        arrays = read_lc2(source_id, view=VIEW)
        view, _, _ = prepare_lc2(arrays, epochs=False, view=VIEW)
    except Exception as error:
        return {"source_id": source_id, "error": f"{type(error).__name__}: {error}"}
    flux = np.full(CENSUS_CADENCES, np.nan)
    flux[view["cadence"].astype(np.int64)] = np.where(
        view["mask"], view["flux"], np.nan
    )
    at, z = flare_z(flux)
    if len(at) < 1000:
        return {"source_id": source_id, "error": "Fewer than 1,000 usable cadences"}
    up, down = at[flare_peaks(z)], at[flare_peaks(-z)]
    return {"source_id": source_id, "flares": events(up[~veto[up]]),
            "dips": events(down[~veto[down]]), "usable_days": len(at) * CADENCE_DAYS}  # fmt: skip


def flares(out=FLARES, workers=8):
    """sap-flares.parquet: flares and same-shape dips of the census curves and of every red
    lane source (M dwarfs, or BP-RP over 2), on cadences that are not focal-plane events:
    cadences (with their neighbours) where 3+ census curves show a flare-shaped peak or dip."""
    feats = pd.read_parquet(CENSUS / "features.parquet", columns=["source_id"])
    rows = len(feats)
    blocks = [(a, min(a + 250, rows), rows) for a in range(0, rows, 250)]
    single_threaded()
    with ProcessPoolExecutor(workers, initializer=single_threaded) as pool:
        census = [r for block in pool.map(census_peaks, blocks) for r in block]
    shared = np.zeros(CENSUS_CADENCES + 2, int)
    for _, up, down, _ in census:
        for peaks in (up, down):
            shared[
                np.unique(np.r_[peaks - 1, peaks, peaks + 1]).clip(0, CENSUS_CADENCES)
            ] += 1
    veto = shared[:CENSUS_CADENCES] >= 3
    found = [{"source_id": str(feats.source_id.iloc[row]), "flares": events(up[~veto[up]]),
              "dips": events(down[~veto[down]]), "usable_days": n * CADENCE_DAYS, "scan": "census"}
             for row, up, down, n in census]  # fmt: skip
    frame = lane_frame()
    red = frame[(frame.population == "M") | (frame.bp_rp > 2)].source_id.astype(str)
    red = sorted(set(red) - {f["source_id"] for f in found})
    with ProcessPoolExecutor(workers, initializer=single_threaded) as pool:
        found += [
            r | {"scan": "red"}
            for r in pool.map(red_peaks, [(s, veto) for s in red], chunksize=16)
        ]
    d = pd.DataFrame(found)
    d.to_parquet(out)
    np.save(Path(out).with_suffix(".veto.npy"), np.flatnonzero(veto))
    return d


def inverted_flare_jobs(frame, plan, out, known, exclude):
    """The SAP census's most flaring curves (`flares`), inverted: every flare becomes a dip."""
    d = pd.read_parquet(FLARES)
    by_id = by_source(frame)
    d = d[(d.flares >= plan["flare_min_events"]) & (5 * d.dips <= d.flares)
          & d.source_id.isin(by_id.index) & ~d.source_id.isin({str(s) for s in exclude})]  # fmt: skip
    d = d.sort_values(["flares", "source_id"], ascending=[False, True]).head(
        plan["inverted_flares"]
    )
    jobs = []
    for row in d.itertuples():
        host, part = lane_host(by_id, row.source_id, known)
        jobs.append({
            "host": host, "kinds": ["control_inverted_flare"], "out": str(out), "plan": plan,
            "part": part, "role": "inverted-flare",
            "inverted_from": {"control_inverted_flare": {
                "flares": int(row.flares), "dips": int(row.dips), "usable_days": float(row.usable_days)}},
        })  # fmt: skip
    return jobs


def sap_only_jobs(frame, plan, out, known):
    sap_only = frame[frame.finite_psf_flat_kbonus == 0]
    jobs = sb.lane_jobs(sap_only, plan | plan["sap_only"], out, known)
    for job in jobs:
        job["plan"], job["part"] = plan, "sap_only"
        pair = job.pop("artifact_pair", None)
        job["artifact_pairs"] = {
            k: pair for k in job["kinds"] if k.startswith("artifact_")
        }
    return jobs


# ---------------------------------------------------------------------- build


def lane_weights(cases, frame, plan, psf_strata, sap_strata):
    """`lane_weight`: how many of the SAP lane's curves a negative case stands for."""
    lane_size = len(frame)
    weight = pd.Series(np.nan, index=cases.index)
    original = cases.kind == "control_original"
    weight[original] = cases.host_weight[original]
    for part, strata in (("twin", psf_strata), ("sap_only", sap_strata)):
        for cls, size in strata.items():
            sel = (
                original
                & cases.hz_stratum
                & (cases.population == cls)
                & (cases.part == part)
            )
            weight[sel] = size / max(sel.sum(), 1)
    pools = leak_pools(frame, plan)
    for label, counts in pools.items():
        for part, count in counts.items():
            in_part = (
                (cases.part == "sap_only")
                if part == "sap_only"
                else (cases.part != "sap_only")
            )
            sel = cases.role.eq(f"contamination-{label}") & in_part
            weight[sel] = count / max(sel.sum(), 1)
    binaries = plan["eclipsing_binary_fraction"] * lane_size
    foreign = lane_foreign_share(cases, plan)
    for kind, total in (
        ("synthetic_binary", binaries),
        ("synthetic_blend", binaries * foreign),
    ):
        sel = cases.kind == kind
        weight[sel] = total / max(sel.sum(), 1)
    m = sap_models()
    donors = int(m["donors"].point.notna().sum())
    weight[cases.kind == "control_artifact"] = lane_size / donors
    rates = artifacts.lane_rates(m)
    for name in artifacts.CLASSES:
        sel = (cases.kind == f"artifact_{name}") & (
            cases.artifact_pair == "control_original"
        )
        weight[sel] = rates[name] * lane_size / max(sel.sum(), 1)
    return cases.assign(lane_weight=weight)


def lane_foreign_share(cases, plan):
    """Weighted share of the lane's curves whose true foreign light reaches the blend floor."""
    drawn = cases[(cases.kind == "control_original") & (cases.role == "lane")]
    reach = (1 - drawn.true_star_flux_fraction) >= plan["blend_min_foreign_light"]
    return float(np.average(reach, weights=drawn.host_weight.astype(float)))


def git_state():
    state = sb.git_state()
    for p in ("calibration/sap_sample.py", "photometry/star_share.py", "photometry/program.py",
              "photometry/flattening.py"):  # fmt: skip
        state["files"][p] = digest(ROOT / p)
    return state


def build(out, plan, workers=8, limit=None):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    require(not any(out.iterdir()), f"{out} is not empty")
    require(shutil.disk_usage(out).free > plan["minimum_free_gib"] * 1024**3,
            "Disk reserve reached")  # fmt: skip
    (out / "light-curves").mkdir()
    (out / "truth").mkdir()
    frame = lane_frame()
    known = sb.known_signals()
    jobs, used = psf_lane_jobs(frame, plan, out)
    jobs += sap_only_jobs(frame, plan, out, known)
    used |= {j["host"]["source_id"] for j in jobs}
    jobs += leak_jobs(frame[frame.finite_psf_flat_kbonus == 0], plan, out, known, used)
    used |= {j["host"]["source_id"] for j in jobs}
    jobs += artifact_control_jobs(frame, plan, out, known, used)
    used |= {j["host"]["source_id"] for j in jobs}
    panel, sap_strata = hz_jobs(frame, plan, out, known, used)
    jobs += panel
    used |= {j["host"]["source_id"] for j in jobs}
    jobs += real_binary_jobs(frame, plan, out, known, used)
    used |= {j["host"]["source_id"] for j in jobs}
    jobs += inverted_flare_jobs(frame, plan, out, known, used)
    jobs += known_planet_extra_jobs(plan, out)
    if limit:
        rng = sb.rng_for("sap-smoke")
        jobs = [
            jobs[i]
            for i in sorted(
                rng.choice(len(jobs), size=min(limit, len(jobs)), replace=False)
            )
        ]
    psf_plan = read(PSF_SAMPLE / "plan.json")
    write(out / "plan.json", plan | {
        "software": git_state(), "jobs": len(jobs), "lane_curves": len(frame),
        "artifact_models": {p.name: receipt(p) for p in sorted(MODELS.iterdir()) if p.is_file()},
        "census": {p.name: receipt(p) for p in sorted(CENSUS.glob("*.parquet"))},
        "leaks": receipt(LEAKS),
        "psf_sample": {"plan": receipt(PSF_SAMPLE / "plan.json"),
                       "cases": receipt(PSF_SAMPLE / "cases.parquet")},
        "hz_stratum_lane_curves": {"twin": psf_plan["hz_stratum_lane_curves"], "sap_only": sap_strata},
    })  # fmt: skip
    shutil.copy(MODELS / "validation.json", out / "artifact-validation.json")
    shutil.copy(DESIGN / "validated-planets.json", out / "validated-planets.json")
    rows, signals, failures, hosts = [], [], [], []
    single_threaded()
    with ProcessPoolExecutor(workers, initializer=single_threaded) as pool:
        for i, result in enumerate(pool.map(build_host, jobs, chunksize=2)):
            if "error" in result:
                failures.append(result)
                continue
            rows += result["rows"]
            signals += result["signals"]
            failures += result["failures"]
            hosts.append({"source_id": result["source_id"]} | result["features"])
            if i % 500 == 0:
                print(
                    f"{i}/{len(jobs)} hosts, {len(rows)} cases, {len(failures)} failures",
                    flush=True,
                )
                require(shutil.disk_usage(out).free > plan["minimum_free_gib"] * 1024**3,
                        "Disk reserve reached")  # fmt: skip
    cases = lane_weights(pd.DataFrame(rows), frame, plan,
                         psf_plan["hz_stratum_lane_curves"], sap_strata)  # fmt: skip
    pd.DataFrame(signals).to_parquet(out / "signals.parquet")
    pd.DataFrame(hosts).drop_duplicates("source_id").to_parquet(
        out / "host-features.parquet"
    )
    write(out / "failures.json", failures)
    cases = write_batches(out, cases, plan)
    summary = {
        "cases": int(len(cases)),
        "by_kind": cases.kind.value_counts().to_dict(),
        "by_part": cases.part.value_counts().to_dict(),
        "by_partition": cases.partition.value_counts().to_dict(),
        "signals": len(signals),
        "failures": len(failures),
        "failures_by_kind": pd.Series([f.get("kind", "host") for f in failures]).value_counts().to_dict(),
        "bytes": int(sum(f.stat().st_size for f in (out / "light-curves").rglob("*") if f.is_file())),
    }  # fmt: skip
    write(out / "summary.json", summary)
    return summary


def write_batches(out, cases, plan):
    """Runner manifests per partition; PSF Flat lane cases name their PSF Flat counterpart."""
    out = Path(out)
    quick = {h for h in cases.source_id.unique()
             if int(sb.keyed("quick", h)[:8], 16) / 0xFFFFFFFF < plan["quick_fraction"]}  # fmt: skip
    cases = cases.assign(
        quick=cases.source_id.isin(quick) | (cases.kind == "validated_boi")
    )
    cases.to_parquet(out / "cases.parquet")
    batches = out / "manifests"
    batches.mkdir(exist_ok=True)
    for part in ("development", "holdout"):
        for label, subset in (("all", cases), ("quick", cases[cases.quick])):
            with open(batches / f"{part}-{label}.jsonl", "w") as stream:
                for row in subset[subset.partition == part].itertuples():
                    entry = {"case_id": row.case_id, "prepared": row.prepared}
                    if isinstance(row.cross_lane, str):
                        entry["cross_lane"] = row.cross_lane
                    stream.write(json.dumps(entry) + "\n")
    return cases


# ----------------------------------------------------------------------- audit


def audit_case(row):
    """Rebuild one case from its truth record and the raw SAP alone; compare with storage."""
    truth = read(row["truth"])
    stored, meta = load_packet(row["prepared"])
    provenance = meta["provenance"]
    fits_path = sb.registered_fits(provenance)
    arrays, prov = sap_arrays(truth["source_id"], fits_path)
    plan = read(Path(row["truth"]).parents[1] / "plan.json")
    true = sky(str(truth["source_id"]), prov["star_share"], plan)
    recorded = {int(q): v for q, v in truth["sky"]["true_share_by_quarter"].items()}
    c = {"arrays": arrays, "provenance": prov, "base": {}}
    clean, _, base = prepare_sap({}, arrays, prov)
    kind = row["kind"]
    rebuilt, rebuilt_meta = clean, base
    share = per_cadence(arrays["quarter"], true)
    if kind.startswith("control_inverted") or kind == "control_scrambled":
        transform = (
            "inverted" if kind.startswith("control_inverted") else "block_scrambled"
        )
        rebuilt = sb.transformed_control(clean, base, transform, truth["seed"],
                                         plan["scramble_block_cadences"])  # fmt: skip
    elif (
        kind in STAR_SIGNALS
        or kind == "synthetic_blend"
        or kind.startswith("artifact_")
    ):
        factor, flat = np.ones(len(arrays["time"])), None
        if truth["signals"]:
            if kind == "synthetic_blend":
                s = truth["signals"][0]
                beta = {int(q): v for q, v in s["blend_share_by_quarter"].items()}
                m = binary_model(arrays["time"], s | {"dilution": 1.0})
                factor = 1 + per_cadence(arrays["quarter"], beta, 0.0) * (m - 1)
            else:
                total = np.ones(len(arrays["time"]))
                for s in truth["signals"]:
                    maker = planet_model if s["kind"] == "planet" else binary_model
                    total *= maker(arrays["time"], s)
                factor = 1 + share * (total - 1)
        if kind.startswith("artifact_"):
            flat, raw_factor = artifacts.replay(truth["artifact"], clean, sap_models())
            native = np.ones(len(clean["time"]))
            native[clean["native_index"]] = raw_factor
            factor = factor * native
        rebuilt, rebuilt_meta = injected(c, factor, flat)
    good = stored["mask"]
    counterpart = truth.get("psf_flat_counterpart")
    if counterpart:
        sample = Path(row["truth"]).parents[1]
        kept, _ = load_packet(counterpart_path(sample, counterpart["prepared"]))
        again, _ = psf_flat_copy(counterpart)
        counterpart = set(kept) == set(again) and all(
            np.array_equal(kept[n], again[n], equal_nan=True) for n in kept
        )
    return {
        "case_id": row["case_id"], "kind": kind,
        "counterpart_identical": counterpart,
        "sky_matches": all(abs(recorded[q] - true[q]) == 0 for q in true),
        "shares_match": meta["star_share_by_quarter"] == rebuilt_meta["star_share_by_quarter"],
        "arrays_identical": set(stored) == set(rebuilt) and all(
            np.array_equal(stored[n], rebuilt[n], equal_nan=True) for n in stored),
        "normalization_matches": rebuilt_meta["normalization_by_quarter"] == meta["normalization_by_quarter"],
        "max_abs_difference": float(np.nanmax(np.abs(rebuilt["flux"][good] - stored["flux"][good]), initial=0.0)),
    }  # fmt: skip


def audit(out, per_kind=200, workers=8):
    """audit.json: sampled cases of every kind rebuilt array by array from their truth record."""
    out = Path(out)
    cases = read_cases(out)
    cases = cases[cases.role != "empty"]  # empty_curves audits its own
    picks = [
        g.sample(min(len(g), per_kind if kind == "synthetic_planet" else per_kind // 4), random_state=3)
        for kind, g in cases.groupby("kind")
    ]  # fmt: skip
    rows = pd.concat(picks).to_dict("records")
    single_threaded()
    with ProcessPoolExecutor(workers, initializer=single_threaded) as pool:
        d = pd.DataFrame(list(pool.map(audit_case, rows, chunksize=4)))
    d.to_parquet(out / "audit.parquet")
    summary = {
        "audited": len(d),
        "by_kind": d.kind.value_counts().to_dict(),
        "sky_matches": bool(d.sky_matches.all()),
        "shares_match": bool(d.shares_match.all()),
        "all_arrays_identical": bool(d.arrays_identical.all()),
        "normalization_matches": bool(d.normalization_matches.all()),
        "max_abs_flux_difference": float(d.max_abs_difference.max()),
        "counterparts_audited": int(d.counterpart_identical.notna().sum()),
        "counterparts_identical": bool(d.counterpart_identical.dropna().astype(bool).all()),
        "mismatched": d[~(d.arrays_identical & d.normalization_matches & d.sky_matches)
                        | d.counterpart_identical.eq(False)].case_id.tolist(),
    }  # fmt: skip
    write(out / "audit.json", summary)
    return summary


def register(out, registry=ROOT / "calibration/sap-sample.json"):
    """calibration/sap-sample.json: receipts of the sample's records."""
    out = Path(out).absolute()
    files = ["plan.json", "summary.json", "quality.json", "audit.json", "cases.parquet",
             "signals.parquet", "host-features.parquet", "failures.json",
             "artifact-validation.json", "validated-planets.json", "empty-curves.json"]  # fmt: skip
    record = {
        "schema": 1, "name": out.name, "state": "BUILT", "view": VIEW, "root": str(out),
        "records": {n: receipt(out / n) for n in files if (out / n).exists()},
        "manifests": {p.stem: receipt(p) for p in sorted((out / "manifests").glob("*.jsonl"))},
    }  # fmt: skip
    write(registry, record)
    return record


# ----------------------------------------------------------------------- leaks


def leak_source(job):
    """Each TPF-target signal folded on one lane source's prepared SAP."""
    source_id, signals = job
    try:
        arrays, provenance = sap_arrays(source_id)
        clean, raw, _ = prepare_sap({}, arrays, provenance)
        features = array_features(clean, raw)
    except Exception as error:
        return [{"source_id": source_id, "error": f"{type(error).__name__}: {error}"}]
    rows = []
    none = np.zeros(len(clean["time"]))
    for s in signals:
        body = {"period_days": s["period_days"], "epoch_bkjd": s["epoch_bkjd"],
                "duration_days": s["duration_days"]}  # fmt: skip
        if body["duration_days"] is None or not np.isfinite(body["duration_days"]):
            body["duration_days"] = sb.folded_duration(clean, body)
        depth = sb.measured_depth(clean, body)
        box = (
            np.abs(phase(clean["time"], body["period_days"], body["epoch_bkjd"]))
            < body["duration_days"] / 2
        )
        snr = (sb.information_snr(clean, none + depth, box, body, features)
               if depth is not None else None)  # fmt: skip
        rows.append(s | {"source_id": source_id, "duration_days": body["duration_days"],
                         "depth_ppm": None if depth is None else 1e6 * depth, "snr": snr,
                         "n_in": int((box & clean["mask"]).sum()),
                         "point_noise_ppm": features.get("point_noise_ppm")})  # fmt: skip
    return rows


def leaks(out=LEAKS, workers=8):
    """sap-leakage.parquet: Kirk binaries and KOIs folded on every other lane source in their TPF."""
    inv = pd.read_parquet(DESIGN / "lane-inventory.parquet",
                          columns=["source_id", "kic", "origin_tpf_kic", "finite_psf_flat_kbonus"])  # fmt: skip
    inv = inv[inv.kic.isna() | (inv.kic != inv.origin_tpf_kic)]
    eb = pd.read_csv(sb.EB_CATALOGUE).drop_duplicates("KIC")
    koi = pd.DataFrame(json.loads(sb.KOI_TABLE.read_text()))
    koi = koi[koi.koi_period.notna() & koi.koi_time0bk.notna()]
    by_target = {}
    for r in eb.itertuples():
        if 0.2 < r.Per < 1000:
            by_target.setdefault(int(r.KIC), []).append({
                "label": "eclipsing_binary", "target": int(r.KIC), "period_days": float(r.Per),
                "epoch_bkjd": float(r.BJD0) - 54833.0, "duration_days": None,
                "morphology": None if pd.isna(r.Morph) else float(r.Morph), "koi": None,
                "disposition": None, "fp_flags": None,
            })  # fmt: skip
    for r in koi.itertuples():
        by_target.setdefault(int(r.kepid), []).append({
            "label": "koi_false_positive" if r.koi_disposition == "FALSE POSITIVE" else "koi_planet",
            "target": int(r.kepid), "period_days": float(r.koi_period),
            "epoch_bkjd": float(r.koi_time0bk),
            "duration_days": float(r.koi_duration) / 24 if r.koi_duration == r.koi_duration else None,
            "morphology": None, "koi": r.kepoi_name, "disposition": r.koi_disposition,
            "fp_flags": json.dumps({k: int(getattr(r, f"koi_fpflag_{k}") or 0)
                                    for k in ("ss", "co", "nt", "ec")}),
        })  # fmt: skip
    pairs = inv[inv.origin_tpf_kic.isin(by_target)]
    jobs = [
        (str(r.source_id), by_target[int(r.origin_tpf_kic)]) for r in pairs.itertuples()
    ]
    single_threaded()
    rows = []
    with ProcessPoolExecutor(workers, initializer=single_threaded) as pool:
        for i, result in enumerate(pool.map(leak_source, jobs, chunksize=8)):
            rows += result
            if i % 2000 == 0:
                print(f"{i}/{len(jobs)}", flush=True)
    d = pd.DataFrame(rows).merge(
        inv[["source_id", "finite_psf_flat_kbonus"]].astype({"source_id": str}), on="source_id", how="left"
    )  # fmt: skip
    d["sap_only"] = d.finite_psf_flat_kbonus == 0
    d.drop(columns="finite_psf_flat_kbonus").to_parquet(out)
    return d


# ------------------------------------------------------------------------ main


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build")
    b.add_argument("out", type=Path)
    b.add_argument("--workers", type=int, default=8)
    b.add_argument(
        "--limit", type=int, default=None, help="Smoke run: a random subset of jobs"
    )
    a = sub.add_parser("audit")
    a.add_argument("out", type=Path)
    a.add_argument("--per-kind", type=int, default=200)
    a.add_argument("--workers", type=int, default=8)
    r = sub.add_parser("register")
    r.add_argument("out", type=Path)
    k = sub.add_parser("leaks")
    k.add_argument("--workers", type=int, default=8)
    for name in ("binaries", "flares"):
        sub.add_parser(name).add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.command == "build":
        print(json.dumps(build(args.out, PLAN, args.workers, args.limit), indent=1))
    elif args.command == "audit":
        print(json.dumps(audit(args.out, args.per_kind, args.workers), indent=1))
    elif args.command == "register":
        print(json.dumps(register(args.out)["records"], indent=1))
    elif args.command == "binaries":
        d = binaries(workers=args.workers)
        good = (d.depth_ppm > 0) & (d.snr >= PLAN["real_binary_min_snr"])
        print(
            len(d),
            "lane binaries;",
            int(good.sum()),
            f"at S/N {PLAN['real_binary_min_snr']}+",
        )
    elif args.command == "flares":
        d = flares(workers=args.workers)
        good = (d.flares >= PLAN["flare_min_events"]) & (5 * d.dips <= d.flares)
        print(len(d), "curves;", int(good.sum()), "flaring")
    elif args.command == "leaks":
        d = leaks(workers=args.workers)
        print(
            len(d),
            "pairs;",
            int(d.error.notna().sum()) if "error" in d else 0,
            "unusable",
        )


if __name__ == "__main__":
    main()
