"""Localize the signals the vetter keeps: their depth maps, the best position, and whether it is their star."""

import hashlib
import io
import math
import types
from pathlib import Path

import numpy as np
from astropy.io import fits

from common import ROOT, digest, load_packet, phase, read, receipt, require, write
from localizator import accelerated_model, gaia_field, mast_pixels, pixel_maps, position
from vetter.single_transits import on_glitches

FETCH_CONNECTIONS = 8


def ready_signals(candidates, vetted):
    """The signals to localize, by detector clock, with their vetted depth; the others' records by identifier."""
    rows = {row["signal_id"]: row for row in vetted["results"]}
    require(len(rows) == len(vetted["results"]), "Duplicate vetted signal ID")
    require(
        set(rows) == {row["signal_id"] for row in candidates}, "Vetted signals differ"
    )
    ready, others = [], {}
    for candidate in candidates:
        name = candidate["signal_id"]
        clock = [candidate[k] for k in ("period", "t0", "tdur")]
        if rows[name].get("disposition", {}).get("state") == "DISMISSED":
            reason = f"Dismissed by vetting policy {vetted.get('policy')}"
            others[name] = {
                "signal_id": name,
                "state": "NOT_RUN",
                "reason": reason,
                "quarters": [],
            }
            continue
        require(
            np.isfinite(clock).all() and clock[0] > 0 and clock[2] > 0,
            "Invalid detected clock",
        )
        ready.append(candidate | {"depth_ppt": rows[name]["metrics"].get("depth_ppt")})
    return ready, others


def transit_quarters(arrays, candidates):
    """Quarters holding a prepared cadence within a duration of some candidate's mid-transit time."""
    time = arrays["time"][arrays["mask"]]
    quarter = arrays["quarter"][arrays["mask"]]
    near = np.zeros(len(time), bool)
    for row in candidates:
        near |= np.abs(phase(time, row["period"], row["t0"])) < row["tdur"]
    return set(np.unique(quarter[near]).tolist())


def stored_pixels(items):
    """(item, bytes) of each TPF on disc, authenticated by its recorded sha256."""
    for item in items:
        raw = Path(item["path"]).read_bytes()
        require(
            hashlib.sha256(raw).hexdigest() == item["sha256"], "Pixel input changed"
        )
        yield item, raw


def open_tpf(raw, item, request, arrays):
    """A TPF's headers and the columns the localizer reads."""
    from astropy.time import Time

    with fits.open(io.BytesIO(accelerated_model.decompress(raw)), memmap=False) as hdus:
        headers = [hdu.header for hdu in hdus]
        table = hdus[1].data
        columns = {name: np.array(table[name]) for name in ("time", "flux", "flux_err")}
        cadence, quality = table["CADENCENO"], table["QUALITY"]
        require(headers[0]["KEPLERID"] == request["parent_kic"], "Wrong parent TPF")
        quarter = int(headers[0]["QUARTER"])
        require(quarter == item["quarter"], "Wrong TPF quarter")
        require(headers[1]["BJDREFI"] == 2454833, "Unexpected TPF time origin")
        require(headers[1]["TIMESYS"] == "TDB", "Unexpected TPF time scale")
        selected = arrays["mask"] & (arrays["quarter"] == quarter)
        allowed = np.isin(cadence, arrays["cadence"][selected])
        allowed &= pixel_maps.clean(quality, request["parent_kic"])
    epoch = Time(np.nanmin(columns["time"]) + 2454833, format="jd")
    return types.SimpleNamespace(
        headers=headers, quarter=quarter, allowed=allowed, epoch=epoch, **columns
    )


def left_out(arrays, candidate, lane, exposure):
    """The signal's transits on glitch days, while two others remain."""
    period, t0, tdur = (candidate[k] for k in ("period", "t0", "tdur"))
    time = arrays["time"][arrays["mask"]]
    first, last = (
        math.ceil((time[0] - t0) / period),
        math.floor((time[-1] - t0) / period),
    )
    centres = t0 + period * np.arange(first, last + 1)
    near = np.searchsorted(time, centres - exposure / 2)
    seen = near < len(time)
    seen[seen] = time[near[seen]] < centres[seen] + exposure / 2
    centres = centres[seen]
    if not len(centres):
        return []
    dropped, _ = on_glitches(centres, tdur, lane)
    return centres[dropped].tolist() if (~dropped).sum() >= 2 else []


def pixel_inputs(request, arrays, candidates, connections):
    """The parent quarters that can hold the candidates' transits, opened from disc or streamed from MAST."""
    if "tpfs" in request:
        listed, client = request["tpfs"], None
    else:
        require(request.get("archive") == "mast", "No native pixel inputs supplied")
        client = mast_pixels.session(connections)
        listed = mast_pixels.listing(request["parent_kic"], client)
    require(listed, "No native pixel inputs supplied")
    quarters = [item["quarter"] for item in listed]
    require(len(quarters) == len(set(quarters)), "Duplicate TPF quarter")
    needed = transit_quarters(arrays, candidates)
    items = [item for item in listed if item["quarter"] in needed]
    covered = set(np.unique(arrays["quarter"][arrays["mask"]]).tolist())
    unread = sorted(set(quarters) - covered), sorted(covered & set(quarters) - needed)
    if client is None:
        source = stored_pixels(items)
    else:
        source = mast_pixels.fetch(items, client, connections)
    tpfs, receipts = [], []
    for item, raw in source:
        tpfs.append(open_tpf(raw, item, request, arrays))
        receipts.append(item)
    order = np.argsort([tpf.quarter for tpf in tpfs], kind="stable")
    return [tpfs[i] for i in order], [receipts[i] for i in order], unread


def localize(
    request,
    candidates,
    arrays,
    metadata,
    glitches,
    field=None,
    connections=FETCH_CONNECTIONS,
):
    """Each candidate's localization, and the pixel files read."""
    from astropy.wcs import WCS

    require(request["coordinate_epoch"] == "J2016", "Use Gaia DR3 coordinates")
    ra, dec, exposure = request["ra_deg"], request["dec_deg"], metadata["exposure_days"]
    lane = metadata.get("view", "psf_flat")
    signals = [
        (
            row["period"],
            row["t0"],
            row["tdur"],
            left_out(arrays, row, lane, exposure) if glitches else [],
        )
        for row in candidates
    ]
    try:
        tpfs, pixels, (uncovered, unread) = pixel_inputs(
            request, arrays, candidates, connections
        )
        stars, names = position.neighbours(ra, dec, field)
    except (mast_pixels.PixelsUnreachable, position.ArchiveUnreachable) as error:
        return unresolved(candidates, error), []
    quarters, inestimable = [], []
    for tpf in tpfs:
        column, row = WCS(tpf.headers[2]).all_world2pix(ra, dec, 0)
        maps = pixel_maps.quarter_maps(
            tpf, tpf.allowed, signals, exposure, float(row), float(column)
        )
        if maps is None:
            uncovered.append(tpf.quarter)
        elif not maps["signals"]:
            inestimable.append(tpf.quarter)
        else:
            quarters.append(maps | {"wcs": WCS(tpf.headers[2]).to_header_string()})
    lists = {
        "quarters_without_transits": unread, "quarters_without_coverage": sorted(uncovered),
        "quarters_not_estimable": sorted(inestimable),
    }  # fmt: skip
    responses = position.aligned(quarters, ra, dec, stars) if quarters else []
    results = []
    for index, row in enumerate(candidates):
        used = [
            (r, q | q["signals"][index])
            for r, q in zip(responses, quarters, strict=True)
            if index in q["signals"]
        ]
        record = {
            "signal_id": row["signal_id"],
            "clock": row,
            "state": "MEASURED" if used else "NO_PIXEL_EVENTS",
        }
        if used:
            record |= located(
                *zip(*used, strict=True), stars, names, row["depth_ppt"], ra, dec
            )
        results.append(record | {"quarters": [q["quarter"] for _, q in used]} | lists)
    return results, pixels


def located(responses, maps, stars, names, depth_ppt, ra, dec):
    """The record of a signal's position, its rival among the Gaia stars and the verdict."""
    own = position.nearest(stars)
    light = position.flux(stars[:, 4])
    found = position.locate(
        position.Sky(responses, maps, tuple(stars[own][2:4])), stars, own, light
    )
    expected = None if depth_ppt is None else depth_ppt / 1e3 * light[own]
    x, y, covariance, cos = (
        found["x"],
        found["y"],
        found["covariance"],
        math.cos(math.radians(dec)),
    )
    distance = math.hypot(x, y)
    along = np.array([x, y]) / distance if distance else np.array([1.0, 0.0])
    sigma = (
        math.sqrt(along @ covariance @ along) if np.isfinite(covariance).all() else None
    )
    errors = np.sqrt(np.diag(covariance)) if sigma else [None, None]
    rival = found["rival"]
    return {
        "verdict": position.verdict(found),
        "metrics": {
            "centerra": ra + x / position.ARCSEC / cos, "centerdec": dec + y / position.ARCSEC,
            "sigmara": errors[0] and errors[0] / position.ARCSEC / cos, "sigmadec": errors[1] and errors[1] / position.ARCSEC,
        },
        "offset": {
            "east_arcsec": x, "north_arcsec": y, "nsigma": sigma and distance / sigma,
            "distance_degrees": distance / position.ARCSEC, "sigma_degrees": sigma and sigma / position.ARCSEC,
        },
        "snr": found["best_snr"], "expected_drop": expected,
        "shift_pixels": float(np.median([np.hypot(*r.shift) for r in responses])), "stars": len(stars),
        "rival": None if rival is None else {
            "source_id": str(names[rival]), "separation_arcsec": float(np.hypot(*stars[rival][:2])),
            "magnitude": float(stars[rival][4]), "behind": found["rival_behind"],
        },
    } | {k: found[k] for k in ("star_snr", "behind", "share", "drop", "drop_error", "quarters_chi2")}  # fmt: skip


def unresolved(candidates, error):
    """Every signal unresolved."""
    return [
        {"signal_id": row["signal_id"], "state": "UNRESOLVED", "clock": row,
         "quarters": [], "reason": str(error)}
        for row in candidates
    ]  # fmt: skip


def run(args, config):
    arrays, packet = load_packet(args.prepared)
    detections = read(args.detections / "detections.json")
    vetting_path = args.vetting / "vetting.json"
    vetted = read(vetting_path)
    request = read(args.request)
    require(
        packet["source_id"]
        == detections["source_id"]
        == request["source_id"]
        == vetted["source_id"],
        "Source identity differs",
    )
    require(packet["time_system"] == "BKJD_TDB", "Expected prepared BKJD_TDB")
    require(
        detections["prepared"]["sha256"] == digest(args.prepared / "packet.json"),
        "Detection and localization photons differ",
    )
    require(
        vetted["detections"]["sha256"] == digest(args.detections / "detections.json"),
        "Vetting and localization detections differ",
    )
    candidates = detections["candidates"]
    ready, others = ready_signals(candidates, vetted)
    settings = config.get("localization", {})
    folder = settings.get("gaia_field")
    field = None
    if folder and ready and (ROOT / folder / "field.json").exists():
        field = gaia_field.Field.load(ROOT / folder)
    connections = settings.get("fetch_connections", FETCH_CONNECTIONS)
    measured, pixels = (
        localize(
            request,
            ready,
            arrays,
            packet,
            "transit" in str(vetted.get("policy")),
            field,
            connections,
        )
        if ready
        else ([], [])
    )
    by_id = others | {row["signal_id"]: row for row in measured}
    results = [by_id[row["signal_id"]] for row in candidates]
    result = {
        "source_id": packet["source_id"],
        "engine": "position",
        "state": "MEASURED" if candidates else "NO_DETECTIONS",
        "request": receipt(args.request),
        "detections": receipt(args.detections / "detections.json"),
        "vetting": receipt(vetting_path),
        "clock_basis": "Detected period, epoch and duration",
        "prepared": receipt(args.prepared / "packet.json"),
        "results": results,
        "decision_policy_applied": True,
        "missing_quarters": request.get("missing_quarters", []),
        "pixels": pixels,
        "gaia": f"field table {folder}, archive beyond it" if field else "ESA archive",
        "mask": "Prepared cadences with finite pixels and QUALITY=0 (custom apertures: but for cosmic rays), without transits on glitch days",
    }
    localized = [row for row in results if row["state"] != "NOT_RUN"]
    if candidates and not localized:
        result["state"] = "NOT_RUN"
    elif any(row["state"] != "MEASURED" for row in localized):
        result["state"] = "UNRESOLVED"
    write(args.out / "localization.json", result)
    return result


def arguments(parser):
    parser.add_argument("prepared", type=Path)
    parser.add_argument("detections", type=Path)
    parser.add_argument("vetting", type=Path)
    parser.add_argument("request", type=Path)
    parser.add_argument("out", type=Path)
