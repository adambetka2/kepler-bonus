"""The numbers and figures of Sects. 2 to 4 of the paper, from the catalogue of the public repository.

paper.py numbers [CATALOGUE]            every number of the text, in its order
paper.py figures [CATALOGUE] [FOLDER]   the six figures, as PDF and PNG (by default in figures/ next to CATALOGUE)
paper.py manifest CATALOGUE FILE        the original v3 search requests, in submission order
paper.py inputs [CATALOGUE]             maintainers only, refresh the archived inputs from the survey

CATALOGUE is the public catalogue/ folder. Only the inputs command needs the external survey and pixel archives.
"""

import json
import math
import sys
import warnings
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from common import DATA  # noqa: E402

CATALOGUE = ROOT.parent / "catalogue"
PRODUCTS = {"psf_flat": "PSF Flat", "sap_flat": "SAP"}
# The rules of the last three tests; a secondary eclipse alone, without a deep primary, is the fourth.
LATER = {"transit_score", "transits_good", "shape_score", "binary_occultation_albedo"}
KINDS = {"planet": "injected planet", "known_planet": "known planet", "unexplained": "false alarm", "eclipsing_binary": "binary",
         "blended_eclipsing_binary": "binary", "contamination_eclipsing_binary": "binary", "real_eclipsing_binary": "binary"}  # fmt: skip
PERIOD_BINS, MES_BINS = np.geomspace(0.5, 500.001, 101), np.geomspace(7.1, 200, 61)
EXAMPLE, EXAMPLE_TPF, EXAMPLE_SEASON = (
    "2077240046296834304",
    7214804,
    (5, 9, 13, 17),
)  # KIC 7214792
EXAMPLE_SKY = (295.8594928269175, 42.71319179524683)  # its Gaia position
ON_EXAMPLE = (
    "psf_flat",
    "2102677179081055488",
)  # a star 20 times brighter lies 3.6 arcsec away
OFF_EXAMPLE = (
    "sap_flat",
    "2076960598545787904",
)  # 9.6 arcsec from Kepler-11, whose transits its light curve shows
warnings.filterwarnings("ignore")


def read(catalogue, name, columns=None):
    """A table of the main campaign: v3/NAME.parquet, or its parts in v3/NAME/."""
    path = Path(catalogue) / "v3" / name
    parts = (
        sorted(path.glob("*.parquet"))
        if path.is_dir()
        else [path.with_suffix(".parquet")]
    )
    return pd.concat(
        [pd.read_parquet(p, columns=columns) for p in parts], ignore_index=True
    )


@lru_cache(maxsize=1)
def survey(catalogue):
    """Every detection of the survey: its period and MES, whether it passed the first two tests and all five, a BOI."""
    columns = ["lane", "source_id", "signal_id", "det_period", "det_mes"]
    dismissed = read(catalogue, "dismissed", columns + ["rules_fired"])
    dismissed["first"] = [
        r is not None and set(r.split(";")) <= LATER for r in dismissed.rules_fired
    ]
    held = read(catalogue, "held", columns).assign(first=False)
    passed = read(catalogue, "passed", columns + ["localization", "boi"]).assign(
        first=True
    )
    rows = pd.concat(
        [dismissed.drop(columns="rules_fired"), held, passed], ignore_index=True
    )
    rows["passed"], rows["boi"] = (
        rows.index >= len(dismissed) + len(held),
        rows.boi.fillna(False).astype(bool),
    )
    return rows.rename(columns={"det_period": "period", "det_mes": "mes"})


@lru_cache(maxsize=1)
def calibration(catalogue):
    """The holdout set: its light curves, and its detections with the first two tests and all five."""
    from calibration.scoring import policy_kept

    curves = read(catalogue, "calibration/curves")
    found = read(catalogue, "calibration/detections")
    found = found[found.partition == "holdout"].reset_index(drop=True)
    found["first"] = np.asarray(
        policy_kept(found, ("linear-score-binary-gate",))["linear-score-binary-gate"]
    )
    found["kept"] = found.vetting_state.eq("KEPT")
    truth = read(catalogue, "calibration/signals")
    return (
        curves[curves.partition == "holdout"],
        found,
        truth[truth.partition == "holdout"],
    )


@lru_cache(maxsize=1)
def holdout(catalogue):
    """The holdout's injected planets, and what vetting keeps of every kind of signal and control light curve."""
    from calibration import vetting_policy
    from calibration.scoring import SYNTHETIC_PLANETS, efficiency_curve
    from vetter.policy import lane_policy, score_lane

    curves, found, truth = calibration(catalogue)
    planets, retained, controls, scores, fits = [], [], [], [], {}
    for lane, product in PRODUCTS.items():
        c = found[found.lane == lane]
        for x, label in zip(
            vetting_policy.feature_frame(c).to_dict("records"), c.origin
        ):
            x = {k: None if v != v else v for k, v in x.items()}
            policy = lane_policy("linear-score", score_lane(lane, x))
            if label in KINDS and all(x[k] is not None for k in policy["weights"]):
                value = (
                    policy["intercept"]
                    + sum(w * x[k] for k, w in policy["weights"].items())
                    - policy["cut"]
                )
                scores.append((product, KINDS[label], value))
        family = curves[curves.lane == lane].set_index("case_id").parent_tpf.astype(str)
        s = truth[
            (truth.lane == lane) & truth.inside_range & truth.enough_transits
        ].copy()
        s["family"], s["information_snr"] = s.case_id.map(family), s.snr
        first = set(zip(c.case_id[c["first"]], c.signal_id[c["first"]]))
        s["first"] = s.recovered & np.array(
            [k in first for k in zip(s.case_id, s.signal_id)], bool
        )
        known = s[s.kind == "known_planet"]
        s = s[(s.origin == "planet") & s.kind.isin(SYNTHETIC_PLANETS)]
        planets.append(
            s.assign(product=product)[
                [
                    "product",
                    "information_snr",
                    "period_days",
                    "detectable",
                    "recovered",
                    "passed",
                ]
            ]
        )
        fits[product] = {
            "search": efficiency_curve(s, 200)["gamma_fit"],
            "vetting": efficiency_curve(
                s.assign(outcome=np.where(s.passed, "exact", "miss")), 200
            )["gamma_fit"],
        }
        for label, group in c.groupby("origin"):
            planets_of = {"planet": s, "known_planet": known}.get(label)
            counts = (len(group), group["first"].sum(), group.kept.sum())
            if planets_of is not None:
                counts = (
                    planets_of.recovered.sum(),
                    planets_of["first"].sum(),
                    planets_of.passed.sum(),
                )
            retained.append((product, label, *map(int, counts)))
        for kind in ("control_original", "control_scrambled", "control_inverted"):
            ids = set(curves.case_id[(curves.lane == lane) & (curves.kind == kind)])
            u = c[c.case_id.isin(ids) & (c.origin == "unexplained")]
            counts = [len(ids), u.case_id.nunique()]
            for stage in ("first", "kept"):
                x = u[u[stage]]
                counts += [
                    x.case_id.nunique(),
                    x.case_id[x.det_period >= 10].nunique(),
                    x.case_id[x.det_period < 10].nunique(),
                ]
            controls.append((product, kind, *counts))
    return {
        "planets": pd.concat(planets, ignore_index=True),
        "signals": pd.DataFrame(retained, columns=["product", "signal", "detected", "first_tests", "passed"]),
        "controls": pd.DataFrame(controls, columns=["product", "control", "light_curves", "detected", "first_tests", "first_tests_above_10d",
                                                    "first_tests_below_10d", "passed", "passed_above_10d", "passed_below_10d"]),
        "scores": pd.DataFrame(scores, columns=["product", "kind", "score_above_threshold"]),
        "fits": fits,
    }  # fmt: skip


def period_data(catalogue):
    """Period and MES histograms of every detection, of those that pass vetting and of the BOIs' signals."""
    rows = survey(catalogue)
    table, planes = (
        {"period_low": PERIOD_BINS[:-1], "period_high": PERIOD_BINS[1:]},
        {"period": PERIOD_BINS, "mes": MES_BINS},
    )
    for lane, name in (("psf_flat", "psf"), ("sap_flat", "sap")):
        of = rows[rows.lane == lane]
        for stage, x in (
            ("detected", of),
            ("passed", of[of.passed]),
            ("on_target", of[of.boi]),
        ):
            table[f"{name}_{stage}"] = np.histogram(x.period, PERIOD_BINS)[0]
            planes[f"{name}_{stage}"] = np.histogram2d(
                x.period, x.mes.clip(7.1, 199.9), (PERIOD_BINS, MES_BINS)
            )[0]
    return pd.DataFrame(table), planes, rows[rows.boi][["lane", "period", "mes"]]


def shares(catalogue):
    """Each source's mean share of its SAP flux over the quarters."""
    c = read(catalogue, "curves", ["lane", "source_id", "star_share"])
    c = c[(c.lane == "sap_flat") & c.star_share.notna()]
    return pd.Series(
        [np.mean([float(q.split(":")[1]) for q in s.split(";")]) for s in c.star_share],
        index=c.source_id.to_numpy(),
    )


def depths(catalogue):
    """Compare actual merged members with on-source support in both products."""
    keys = ["lane", "signal_id", "source_id"]
    members = read(catalogue, "boi-members", keys + ["boi_id"])
    passed = read(
        catalogue,
        "passed",
        keys + ["det_period", "det_mes", "m_depth_ppt", "localization"],
    )
    rows = members.merge(passed, on=keys, validate="1:1")
    if len(rows) != len(members):
        raise ValueError("Missing BOI measurement")
    rows = rows[rows.localization == "ON_STAR"]
    both = rows[rows.lane == "psf_flat"].merge(
        rows[rows.lane == "sap_flat"],
        on=["boi_id", "source_id"],
        suffixes=("_psf", "_sap"),
        validate="1:1",
    )
    both["share"] = both.source_id.map(shares(catalogue))
    return both.rename(columns={"det_period_psf": "period_psf", "det_mes_psf": "mes_psf", "det_mes_sap": "mes_sap",
                                "m_depth_ppt_psf": "depth_ppt_psf", "m_depth_ppt_sap": "depth_ppt_sap"})  # fmt: skip


def stages(catalogue):
    """Light curves and signals at every stage of the survey, by product, and the BOIs."""
    rows, curves = survey(catalogue), read(catalogue, "curves", ["lane", "source_id"])
    bois = read(catalogue, "candidates")
    record = {}
    for lane, name in PRODUCTS.items():
        k, passed = (
            rows[(rows.lane == lane) & rows["first"]],
            rows[(rows.lane == lane) & rows.passed],
        )
        record[name] = {
            "light_curves": int((curves.lane == lane).sum()), "detections": int((rows.lane == lane).sum()),
            "first_tests": len(k), "passed": len(passed), "on_star": int((passed.localization == "ON_STAR").sum()),
            "boi_signals": int(k.boi.sum()), "verdicts": passed.localization.value_counts().to_dict(),
            "curves_first_tests": int(k.source_id.nunique()), "curves_passed": int(passed.source_id.nunique()),
            "curves_passed_above_10d": int(passed[passed.period >= 10].source_id.nunique()),
            "curves_passed_below_10d": int(passed[passed.period < 10].source_id.nunique()),
        }  # fmt: skip
    record["bois"] = {"signals": len(bois), "stars": int(bois.source_id.nunique()), "both": int(bois.lanes.str.contains(r"\+").sum()),
                      "above_10d": int((bois.period >= 10).sum()), "known_to_kepler": int(bois.kepler_signals.notna().sum())}  # fmt: skip
    return record


def kois(catalogue):
    """The KOI test: confirmed and candidate KOIs detected on a neighbour, their host found in Gaia, S/N of 4 or more."""
    k = read(catalogue, "contamination")
    k = k[
        k.disposition.isin(["CONFIRMED", "CANDIDATE"])
        & k.host_localization.notna()
        & k.host_source_id.notna()
        & k.host_source_id.astype(str).ne(k.source_id.astype(str))
        & (k.pixel_snr >= 4)
    ].copy()
    k["separation_arcsec"] = k.host_separation_arcsec
    k["error"] = np.hypot(
        k.offset_east_arcsec - k.host_east_arcsec,
        k.offset_north_arcsec - k.host_north_arcsec,
    )
    return k


def sky_maps():
    """The S/N of a transit at every place around two signals, from their maps (calibration/localization_maps.py)."""
    import pickle

    from calibration import localization as local
    from localizator import position

    signals, _ = local.results()
    out = {}
    for tag, (lane, source) in (("on", ON_EXAMPLE), ("off", OFF_EXAMPLE)):
        row = (
            signals[(signals.lane == lane) & (signals.source_id == source)]
            .sort_values("mes")
            .iloc[-1]
        )
        maps = pickle.loads(
            (local.OUT / "maps" / f"{int(row.origin_tpf_kic)}.pickle").read_bytes()
        )[lane, row.signal_id]
        stars, _ = position.neighbours(row.ra_deg, row.dec_deg, local.field())
        own = position.nearest(stars)
        sky = position.Sky(
            position.aligned(maps, row.ra_deg, row.dec_deg, stars),
            maps,
            tuple(stars[own][2:4]),
        )
        axis = np.arange(-14, 14.01, 0.5)
        out |= {f"{tag}_snr": np.array([[sky.significance(x, y, (row.peak_pmra, row.peak_pmdec), row.peak_limit) for x in axis] for y in axis]), f"{tag}_stars": stars,
                f"{tag}_at": [row.x, row.y], "axis": axis}  # fmt: skip
    return out


def example_data(catalogue):
    """One star's light curves (raw SAP, SAP flattened and corrected, PSF Flat) and its transit depth in every pixel."""
    from astropy.io import fits
    from astropy.wcs import WCS

    from calibration import sample_builder, sap_sample

    listed = read(
        catalogue, "passed", ["lane", "source_id", "det_period", "det_t0", "det_tdur"]
    )
    row = listed[(listed.source_id == int(EXAMPLE)) & (listed.lane == "psf_flat")].iloc[
        0
    ]
    ra, dec = EXAMPLE_SKY
    arrays, provenance = sap_sample.sap_arrays(EXAMPLE)
    sap, raw, meta = sap_sample.prepare_sap(
        sap_sample.base_metadata({"source_id": EXAMPLE}, {}), arrays, provenance
    )
    m = sap["mask"]
    share = np.array(
        [
            meta["star_share_by_quarter"].get(str(int(q)), np.nan)
            for q in sap["quarter"][m]
        ],
        float,
    )
    level = np.array(
        [meta["normalization_by_quarter"][str(int(q))] for q in sap["quarter"][m]],
        float,
    )
    psf, _, _ = sample_builder.prepare_lc2(sample_builder.lc2_arrays(EXAMPLE)[0])
    p = psf["mask"]
    period, epoch, duration = (
        float(row.det_period),
        float(row.det_t0),
        float(row.det_tdur),
    )
    events, images = [], []
    for f in sorted(
        (DATA / "pixels/kepler").glob(f"kplr{EXAMPLE_TPF:09d}-*_lpd-targ.fits.gz")
    ):
        with fits.open(f) as h:
            if h[0].header["QUARTER"] not in EXAMPLE_SEASON:
                continue
            good = (h[1].data["QUALITY"] == 0) & np.isfinite(h[1].data["TIME"])
            flux, time = h[1].data["FLUX"][good].astype(float), h[1].data["TIME"][good]
            images.append(np.median(flux, axis=0))
            sky, target = (
                WCS(h[2].header),
                (h[0].header["RA_OBJ"], h[0].header["DEC_OBJ"]),
            )
        for k in range(
            math.ceil((time.min() - epoch) / period),
            int((time.max() - epoch) / period) + 1,
        ):
            offset = time - (epoch + k * period)
            inside, around = (
                np.abs(offset) < 0.35 * duration,
                (np.abs(offset) > 0.7 * duration) & (np.abs(offset) < 2.2 * duration),
            )
            if (
                inside.sum() < 2
                or (around & (offset < 0)).sum() < 3
                or (around & (offset > 0)).sum() < 3
            ):
                continue
            line = np.linalg.lstsq(
                np.c_[np.ones(around.sum()), offset[around]],
                flux[around].reshape(around.sum(), -1),
                rcond=None,
            )[0]
            events.append(
                (
                    line[0]
                    + np.outer(offset[inside], line[1])
                    - flux[inside].reshape(inside.sum(), -1)
                ).mean(axis=0)
            )
    shape = images[0].shape
    field = {
        k: np.load(DATA / f"gaia-dr3-kepler-field/{k}.npy", mmap_mode="r")
        for k in ("dec", "ra", "phot_g_mean_mag")
    }
    near = slice(*np.searchsorted(field["dec"], (dec - 0.01, dec + 0.01)))
    stars = np.c_[field["ra"][near], field["dec"][near], field["phot_g_mean_mag"][near]]
    stars = stars[(np.abs(stars[:, 0] - ra) < 0.014) & (stars[:, 2] < 19)]
    return {
        "period": period, "epoch": epoch, "duration": duration,
        "sap_time": sap["time"][m], "sap_quarter": sap["quarter"][m], "sap_raw": raw[m], "sap_corrected": sap["flux"][m],
        "share": share, "level": level, "psf_time": psf["time"][p], "psf_quarter": psf["quarter"][p], "psf_flux": psf["flux"][p],
        "pixel_depth": np.median(events, axis=0).reshape(shape), "pixel_flux": np.mean(images, axis=0), "transits": len(events),
        "target": sky.all_world2pix([target], 0)[0], "source": sky.all_world2pix([(ra, dec)], 0)[0],
        "stars": np.c_[sky.all_world2pix(stars[:, :2], 0), stars[:, 2]],
    }  # fmt: skip


# The figures. Colours follow the photometric product everywhere: PSF Flat is blue, SAP is orange.
import matplotlib as mpl  # noqa: E402

mpl.use("pdf")
import matplotlib.patheffects as pe  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, LogNorm  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, MultipleLocator, NullLocator  # noqa: E402


class fs:
    """The figure style, sized to A&A's columns."""

    plt = plt
    COLUMN, PAGE = 90 / 25.4, 184 / 25.4  # inches, the class's own widths
    INK, GREY, LIGHT = "#191919", "#666666", "#e4e4e4"
    # Checked for colour-blind readers; use them in this order.
    BLUE, ORANGE, TEAL = "#257de0", "#f47230", "#00b894"

    @staticmethod
    def column(rows=1, cols=1, height=2.4, **kw):
        return plt.subplots(rows, cols, figsize=(fs.COLUMN, height), **kw)

    @staticmethod
    def page(rows=1, cols=2, height=2.4, **kw):
        fig, axes = plt.subplots(rows, cols, figsize=(fs.PAGE, height), **kw)
        fig.get_layout_engine().set(wspace=0.06)
        return fig, axes


mpl.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "mathtext.fontset": "stixsans",
    "font.size": 7.5, "axes.labelsize": 8, "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "text.color": fs.INK, "axes.labelcolor": fs.INK, "xtick.color": fs.INK, "ytick.color": fs.INK, "axes.edgecolor": fs.INK,
    "axes.linewidth": 0.6, "lines.linewidth": 1.2, "lines.markersize": 4, "axes.prop_cycle": mpl.cycler(color=[fs.BLUE, fs.ORANGE, fs.TEAL]),
    "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.minor.visible": True, "ytick.minor.visible": True, "xtick.minor.width": 0.4, "ytick.minor.width": 0.4,
    "legend.frameon": False, "figure.constrained_layout.use": True, "pdf.fonttype": 42,
})  # fmt: skip
COLOUR = {"PSF Flat": fs.BLUE, "SAP": fs.ORANGE}
DARK = {"PSF Flat": "#0f4c99", "SAP": "#b4430c"}
PALE = {"PSF Flat": "#e4eefc", "SAP": "#fdebe2"}
MARK = {"PSF Flat": "o", "SAP": "s"}
DENSITY = LinearSegmentedColormap.from_list(
    "density", ["#f3f7f7", "#bfe0dc", "#5fb3ab", "#1d7a78", "#0c4350", "#07202b"]
)
HALO = [pe.withStroke(linewidth=2.2, foreground="white")]


def thin(n):
    return f"{n:,}".replace(",", "\u2009") if n >= 10000 else str(n)


def wilson(k, n, z=1.96):
    k, n = np.asarray(k, float), np.asarray(n, float)
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return 100 * p, 100 * np.array([p - (centre - half), centre + half - p]).clip(0)


def tag(ax, letter, title=None, colour=fs.INK, x=0.018, y=0.955, gap=0.055, **kw):
    ax.text(
        x,
        y,
        letter,
        transform=ax.transAxes,
        va="top",
        weight="bold",
        size=8.5,
        path_effects=HALO,
        zorder=9,
    )
    if title:
        ax.text(
            x + gap,
            y,
            title,
            transform=ax.transAxes,
            va="top",
            color=colour,
            size=7.5,
            path_effects=HALO,
            zorder=9,
            **kw,
        )


def plain_log(axis, ticks):
    axis.set_major_locator(FixedLocator(ticks))
    axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    axis.set_minor_formatter(FuncFormatter(lambda v, _: ""))


def pipeline(s):
    """Flow of the light curves and signals through the pipeline."""
    fig, ax = fs.column(height=3.72)
    ax.set(xlim=(0, 90), ylim=(-5.4, 89.2))
    ax.axis("off")
    rows = [
        (label, tuple(s[p][key] for p in COLOUR), process)
        for label, key, process in (
            (
                "Input light curves",
                "light_curves",
                "Preparation (Sect. 3.1), transit search (Sect. 3.2)",
            ),
            (
                "Detections",
                "detections",
                "Linear score, eclipsing-binary test (Sect. 3.3)",
            ),
            (
                "Passed two tests",
                "first_tests",
                "Individual transits, secondary eclipse, shape (Sect. 3.3)",
            ),
            ("Passed all tests", "passed", "Pixel localization (Sect. 3.4)"),
            ("On source", "on_star", "Common signals counted once"),
        )
    ]
    centres, width, top, step, tall = (
        {"PSF Flat": 21.5, "SAP": 68.5},
        42,
        78.6,
        15.7,
        8.8,
    )
    box = dict(boxstyle="round,pad=0,rounding_size=1.1")
    for name, x in centres.items():
        ax.text(
            x,
            87.2,
            name,
            ha="center",
            va="center",
            weight="bold",
            color=COLOUR[name],
            size=8.5,
        )
    for i, (label, counts, process) in enumerate(rows):
        y = top - i * step
        for (name, x), n in zip(centres.items(), counts):
            ax.add_patch(
                FancyBboxPatch(
                    (x - width / 2, y - tall / 2),
                    width,
                    tall,
                    fc=PALE[name],
                    ec=COLOUR[name],
                    lw=0.7,
                    **box,
                )
            )
            ax.text(
                x - width / 2 + 2.2,
                y,
                label,
                ha="left",
                va="center",
                size=6.8,
                color="#444444",
            )
            ax.text(
                x + width / 2 - 2.2,
                y - 0.1,
                thin(n),
                ha="right",
                va="center",
                size=8.6,
                weight="bold",
                color=DARK[name],
            )
            ax.add_patch(
                FancyArrowPatch(
                    (x + (-15 if x < 45 else 15), y - tall / 2 - 0.3),
                    (x + (-15 if x < 45 else 15), y - step + tall / 2 + 0.3),
                    arrowstyle="-|>",
                    mutation_scale=6,
                    lw=0.7,
                    color=fs.GREY,
                    shrinkA=0,
                    shrinkB=0,
                )
            )
        ax.text(
            45,
            y - step / 2 + 0.2,
            process,
            ha="center",
            va="center",
            size=6.6,
            color=fs.INK,
            bbox=dict(fc="white", ec="none", pad=1.1),
        )
    y = top - len(rows) * step
    ax.add_patch(
        FancyBboxPatch(
            (0.5, y - tall / 2), 89, tall, fc="#ededed", ec=fs.INK, lw=0.8, **box
        )
    )
    ax.text(
        2.7, y, "Objects of interest", ha="left", va="center", size=6.8, color="#444444"
    )
    ax.text(
        87.3,
        y - 0.1,
        f"{thin(s['bois']['signals'])} around {thin(s['bois']['stars'])} stars",
        ha="right",
        va="center",
        size=8.6,
        weight="bold",
    )
    return fig


def transit_model(hours, flux, duration, period):
    """A limb-darkened transit fitted to the folded light curve."""
    import batman
    from scipy.optimize import least_squares

    def curve(p, x):
        t = batman.TransitParams()
        t.t0, t.per, t.rp, t.a, t.ecc, t.w, t.limb_dark, t.u = (
            p[4],
            period,
            abs(p[0]),
            p[1],
            0,
            90,
            "quadratic",
            [0.4, 0.25],
        )
        t.inc = math.degrees(math.acos(min(abs(p[2]) / p[1], 1)))
        return p[3] * batman.TransitModel(
            t, x / 24, supersample_factor=7, exp_time=0.0204
        ).light_curve(t)

    start = [
        math.sqrt(max(np.median(flux) - np.percentile(flux, 1), 1e-4)),
        period / math.pi / duration,
        0.3,
        1.0,
        0.0,
    ]
    fit = least_squares(
        lambda p: curve(p, hours) - flux,
        start,
        loss="soft_l1",
        f_scale=1e-3,
        bounds=([0.01, 3, 0, 0.99, -0.05], [0.3, 60, 1.1, 1.01, 0.05]),
    )
    grid = np.linspace(-6, 6, 600)
    return grid, curve(fit.x, grid) / fit.x[3], fit.x[3]


def example(d, depth):
    """One star through the preparation, and the depths of all signals common to both products."""
    period, epoch, duration = (
        float(d["period"]),
        float(d["epoch"]),
        float(d["duration"]),
    )
    before = 1 + (d["sap_corrected"] - 1) * d["share"]
    raw = d["sap_raw"] / d["level"]
    fig = fs.plt.figure(figsize=(fs.PAGE, 4.3))
    rows = fig.add_gridspec(2, 1, height_ratios=[1, 1])
    strips = rows[0].subgridspec(2, 1, hspace=0.0)
    low = rows[1].subgridspec(1, 3, width_ratios=[1.15, 1.3, 0.62], wspace=0.09)

    quarters = (7, 8, 9)
    q = np.isin(d["sap_quarter"], quarters)
    t = d["sap_time"][q]
    a = fig.add_subplot(strips[0])
    b = fig.add_subplot(strips[1], sharex=a)
    a.plot(t, raw[q], ".", ms=2.0, color="#8d8d8d", mew=0, rasterized=True)
    for k in quarters:
        s = d["sap_quarter"] == k
        a.plot(d["sap_time"][s], (raw / before)[s], color=fs.INK, lw=1.0)
        a.text(
            d["sap_time"][s].mean(),
            1.0175,
            f"Quarter {k}",
            ha="center",
            va="top",
            size=7,
            color=fs.GREY,
        )
    b.plot(
        t,
        d["sap_corrected"][q],
        ".",
        ms=2.0,
        color=COLOUR["SAP"],
        mew=0,
        rasterized=True,
    )
    centres = epoch + period * np.arange(
        math.ceil((t.min() - epoch) / period), (t.max() - epoch) / period
    )
    seen = [c for c in centres if (np.abs(t - c) < 0.3 * duration).sum() >= 2]
    b.plot(seen, np.full(len(seen), 0.9865), "D", ms=3, color=DARK["SAP"], mew=0)
    a.set(ylim=(0.9795, 1.0195), ylabel="SAP flux")
    b.set(
        ylim=(0.9835, 1.0065),
        ylabel="Corrected flux",
        xlabel="Time [BJD $-$ 2454833]",
        xlim=(t.min() - 2, t.max() + 2),
    )
    a.tick_params(labelbottom=False)
    a.yaxis.set_major_locator(MultipleLocator(0.01))
    b.yaxis.set_major_locator(MultipleLocator(0.01))
    tag(a, "a", x=0.006, y=0.93)
    tag(b, "b", x=0.006, y=0.93)

    ax = fig.add_subplot(low[0])
    edges = np.arange(-6, 6.01, 0.5)
    for i, (name, time, flux) in enumerate(
        (
            ("PSF Flat", d["psf_time"], d["psf_flux"]),
            ("SAP", d["sap_time"], d["sap_corrected"]),
        )
    ):
        hours = 24 * ((time - epoch + period / 2) % period - period / 2)
        use = np.abs(hours) < 6
        grid, model, level = transit_model(
            hours[use], flux[use].astype(float), duration, period
        )
        shift = -0.0135 * i
        ax.plot(
            hours[use],
            flux[use] / level + shift,
            ".",
            ms=1.6,
            color=COLOUR[name],
            alpha=0.45,
            mew=0,
            rasterized=True,
        )
        ax.plot(grid, model + shift, color=fs.INK, lw=0.9)
        index = np.digitize(hours[use], edges)
        middle = [
            np.median((flux[use] / level)[index == k]) + shift
            for k in range(1, len(edges))
        ]
        ax.plot(
            0.5 * (edges[1:] + edges[:-1]),
            middle,
            "o",
            ms=3.4,
            mfc="white",
            mec=fs.INK,
            mew=0.7,
        )
        ax.text(
            -5.75,
            1.0032 + shift,
            name if name == "PSF Flat" else "SAP, corrected",
            color=DARK[name],
            size=7,
            va="bottom",
            path_effects=HALO,
        )
        ax.text(
            5.75,
            1.0032 + shift,
            f"{1e3 * (1 - model.min()):.1f} ppt",
            color=DARK[name],
            size=7,
            va="bottom",
            ha="right",
            path_effects=HALO,
        )
    ax.set(
        xlabel="Time from mid-transit [h]",
        ylabel="Relative flux",
        xlim=(-6, 6),
        ylim=(0.9745, 1.0085),
    )
    tag(ax, "c", y=0.97)

    ax = fig.add_subplot(low[1])
    s = depth[
        (depth.mes_psf > 12)
        & (depth.mes_sap > 12)
        & (depth.depth_ppt_psf > 0)
        & (depth.depth_ppt_sap > 0)
        & depth.share.notna()
    ]
    ratio = s.depth_ppt_sap / s.depth_ppt_psf
    ax.axhline(1, color=fs.INK, lw=0.7, ls=":")
    ax.plot(s.share, ratio, "o", ms=2.4, color=COLOUR["SAP"], alpha=0.5, mew=0)
    edges = [0.01, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.001]
    groups = [(s.share >= u) & (s.share < v) for u, v in zip(edges, edges[1:])]
    x = [s.share[g].median() for g in groups]
    ax.plot(
        x,
        [ratio[g].median() for g in groups],
        "-o",
        color=DARK["SAP"],
        mfc="white",
        ms=3.8,
        mew=0.9,
        lw=1.2,
    )
    ax.plot(
        x,
        [(ratio * s.share)[g].median() for g in groups],
        "--^",
        color="#6b6b6b",
        mfc="white",
        ms=3.8,
        mew=0.9,
        lw=1.0,
    )
    ax.text(0.27, 5.2, "corrected", color=DARK["SAP"], size=7, path_effects=HALO)
    ax.text(
        0.13, 0.36, "approx. uncorrected", color="#555555", size=7, path_effects=HALO
    )
    ax.set(
        yscale="log",
        xlabel="Share of the source in the SAP flux, $s$",
        ylabel="Transit depth, SAP / PSF Flat",
        xlim=(0, 1.02),
        ylim=(0.2, 60),
    )
    plain_log(ax.yaxis, [0.2, 0.5, 1, 2, 5, 10, 20, 50])
    tag(ax, "d", y=0.97)

    pair = low[2].subgridspec(2, 1, hspace=0.02)
    for i, (key, label, colours) in enumerate(
        (
            ("pixel_flux", "Flux", ["#ffffff", "#c9c9c9", "#7a7a7a", "#262626"]),
            (
                "pixel_depth",
                "Transit depth",
                ["#ffffff", "#bfe9dd", fs.TEAL, "#00503f"],
            ),
        )
    ):
        ax = fig.add_subplot(pair[i])
        image = d[key].clip(0)
        ax.imshow(
            np.sqrt(image) if key == "pixel_flux" else image,
            origin="lower",
            cmap=LinearSegmentedColormap.from_list(key, colours),
            interpolation="nearest",
        )
        ax.vlines(np.arange(0.5, 4), -0.5, 3.5, color="#bdbdbd", lw=0.4)
        ax.hlines(np.arange(0.5, 3), -0.5, 4.5, color="#bdbdbd", lw=0.4)
        ax.tick_params(which="both", length=0, labelbottom=False, labelleft=False)
        ax.plot(*d["target"], "+", color=fs.INK if i else "white", ms=6, mew=1.1)
        ax.plot(
            *d["source"],
            "*",
            color=COLOUR["SAP"],
            ms=8.5,
            mec="white",
            mew=0.6,
            clip_on=False,
            zorder=5,
        )
        ax.set(xlim=(-0.5, 5.0), ylim=(-0.5, 3.5))
        ax.text(-0.38, -0.36, label, size=7, path_effects=HALO)
        if i:
            ax.text(
                d["target"][0],
                d["target"][1] + 0.3,
                "Kepler target",
                size=6,
                ha="center",
                path_effects=HALO,
            )
            ax.text(
                4.3,
                1.95,
                "source",
                size=6,
                ha="center",
                color=DARK["SAP"],
                path_effects=HALO,
            )
        if i == 0:
            tag(ax, "e", y=0.95)
        for side in ax.spines.values():
            side.set_visible(False)
        ax.add_patch(
            Rectangle((-0.5, -0.5), 5, 4, fill=False, lw=0.7, ec=fs.INK, clip_on=False)
        )
    return fig


def periods(d, m, bois):
    """Period and MES of the detections and of the on-target signals."""
    edges = np.r_[d.period_low, d.period_high.iloc[-1]]
    fig = fs.plt.figure(figsize=(fs.PAGE, 4.0))
    grid = fig.add_gridspec(
        3,
        3,
        height_ratios=[0.86, 1, 1],
        width_ratios=[1, 1, 0.022],
        hspace=0.02,
        wspace=0.03,
    )
    norm = LogNorm(1, 1e4)
    for column, (name, key) in enumerate((("PSF Flat", "psf"), ("SAP", "sap"))):
        top = fig.add_subplot(grid[0, column])
        top.stairs(d[f"{key}_detected"], edges, color="#7d7d7d", lw=1)
        top.stairs(
            d[f"{key}_passed"], edges, fill=True, color=COLOUR[name], alpha=0.35, lw=0
        )
        top.stairs(d[f"{key}_on_target"], edges, color=DARK[name], lw=1)
        top.plot([], [], color="#7d7d7d", lw=1, label="detections")
        top.fill_between(
            [], [], color=COLOUR[name], alpha=0.35, lw=0, label="passed vetting"
        )
        top.plot([], [], color=DARK[name], lw=1, label="BOIs")
        top.legend(
            loc="upper left",
            bbox_to_anchor=(0.215 if key == "psf" else 0.16, 1.0),
            ncol=3,
            columnspacing=1.1,
            handlelength=1.3,
            handletextpad=0.5,
        )
        top.set(xscale="log", yscale="log", xlim=(0.5, 500), ylim=(0.7, 8e6))
        tag(top, "ab"[column], name, COLOUR[name], y=0.94, weight="bold")
        axes = [top]
        for row, (stage, title) in enumerate(
            (("detected", "Detections"), ("on_target", "BOIs")), 1
        ):
            ax = fig.add_subplot(grid[row, column], sharex=top)
            if stage == "detected":
                z = m[f"{key}_{stage}"].T.astype(float)
                z[-1] = 0  # the last bin holds everything above it
                mesh = ax.pcolormesh(
                    m["period"],
                    m["mes"],
                    np.where(z > 0, z, np.nan),
                    norm=norm,
                    cmap=DENSITY,
                    rasterized=True,
                )
            else:
                b = bois[bois.lane == f"{key}_flat"]
                ax.plot(
                    b.period,
                    b.mes,
                    MARK[name],
                    ms=2.0,
                    color=DARK[name],
                    alpha=0.55,
                    mew=0,
                    rasterized=True,
                )
            ax.set(yscale="log", ylim=(7.1, 200))
            plain_log(ax.yaxis, [10, 20, 50, 100, 200])
            tag(ax, "cdef"[2 * row - 2 + column], title, y=0.94)
            axes.append(ax)
            if row == 1:
                ax.tick_params(labelbottom=False)
            else:
                ax.set_xlabel("Orbital period [d]")
            if column == 0:
                ax.set_ylabel("MES")
            else:
                ax.tick_params(labelleft=False)
        plain_log(axes[-1].xaxis, [0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500])
        top.tick_params(labelbottom=False)
        if column == 0:
            top.set_ylabel("Signals per bin")
        else:
            top.tick_params(labelleft=False)
        for ax in axes:
            ax.axvline(372, color=fs.INK, lw=0.6, ls=":")
        top.text(
            350,
            1.2,
            "372 d",
            rotation=90,
            ha="right",
            va="bottom",
            size=6.5,
            color=fs.INK,
            path_effects=HALO,
        )
    bar = fig.colorbar(mesh, cax=fig.add_subplot(grid[1, 2]))
    bar.set_label("Signals per bin")
    bar.outline.set_linewidth(0.6)
    return fig


def gamma_cdf(x, fit):
    from scipy.stats import gamma

    return 100 * fit["c"] * gamma.cdf(x, fit["a"], scale=fit["b"])


def smooth(s, column, periods, ratios, widths=(0.42, 0.075)):
    """Recovered fraction around every period and S/N: a Gaussian kernel mean in their logarithms."""
    x, y, hit = (
        np.log(s.period_days.to_numpy()),
        np.log(s.information_snr.to_numpy()),
        s[column].to_numpy(float),
    )
    out = np.empty((len(ratios), len(periods)))
    for i, r in enumerate(np.log(ratios)):
        for j, p in enumerate(np.log(periods)):
            w = np.exp(-0.5 * (((x - p) / widths[0]) ** 2 + ((y - r) / widths[1]) ** 2))
            out[i, j] = 100 * (w * hit).sum() / w.sum() if w.sum() > 3 else np.nan
    return out


def efficiency(d, fits):
    """Recovery of the holdout's injected planets against period and S/N."""
    fig, axes = fs.page(1, 3, height=2.75, width_ratios=[1, 1, 0.95])
    periods, ratios = np.geomspace(0.5, 185, 60), np.geomspace(4, 13.6, 60)
    for ax, name, letter in zip(axes, COLOUR, "ab"):
        s = d[
            (d["product"] == name) & (d.information_snr > 3) & (d.information_snr < 60)
        ]
        lost, found = s[~s.recovered], s[s.recovered]
        ax.plot(
            lost.period_days,
            lost.information_snr,
            "x",
            ms=1.9,
            color="#a3a3a3",
            mew=0.45,
            rasterized=True,
        )
        ax.plot(
            found.period_days,
            found.information_snr,
            "o",
            ms=2.0,
            color=COLOUR[name],
            alpha=0.55,
            mew=0,
            rasterized=True,
        )
        for column, style in (("recovered", "-"), ("passed", "--")):
            lines = ax.contour(
                periods,
                ratios,
                smooth(s, column, periods, ratios),
                levels=[50, 80],
                colors=[fs.INK],
                linewidths=[1.3, 0.9],
                linestyles=style,
            )
            for artist in np.ravel([lines]):
                artist.set_path_effects(
                    [pe.withStroke(linewidth=2.6, foreground="white")]
                )
        for level, height in (
            ("80%", 12.3 if name == "PSF Flat" else 12.4),
            ("50%", 7.0 if name == "PSF Flat" else 7.35),
        ):
            ax.text(
                0.56,
                height,
                level,
                size=7,
                weight="bold",
                va="center",
                path_effects=HALO,
            )
        ax.axvspan(200, 500, color="#e9e9e9", lw=0, zorder=0)
        ax.text(
            316,
            3.25,
            "few\ninjections",
            ha="center",
            va="bottom",
            size=6,
            color=fs.GREY,
            rotation=90,
        )
        ax.set(
            xscale="log",
            yscale="log",
            xlim=(0.5, 500),
            ylim=(3, 60),
            xlabel="Orbital period [d]",
        )
        plain_log(ax.xaxis, [0.5, 1, 5, 20, 100, 500])
        plain_log(ax.yaxis, [3, 5, 7, 10, 20, 50])
        tag(ax, letter, name, COLOUR[name], y=0.965, gap=0.065, weight="bold")
    axes[0].set_ylabel("Expected S/N")
    axes[1].tick_params(labelleft=False)
    ax = axes[2]
    x = np.geomspace(3, 60, 300)
    edges = np.array([3, 4, 5, 6, 7.1, 8.5, 10, 12, 15, 20, 30, 60])
    for name in COLOUR:
        s = d[d["product"] == name]
        groups = [
            s[(s.information_snr >= u) & (s.information_snr < v)]
            for u, v in zip(edges, edges[1:])
        ]
        p, e = wilson([g.recovered.sum() for g in groups], [len(g) for g in groups])
        ax.plot(x, gamma_cdf(x, fits[name]["search"]), color=COLOUR[name], lw=1.3)
        ax.plot(
            x, gamma_cdf(x, fits[name]["vetting"]), color=COLOUR[name], lw=1.0, ls="--"
        )
        ax.errorbar(
            [g.information_snr.median() for g in groups],
            p,
            e,
            fmt=MARK[name],
            color=COLOUR[name],
            mfc="white",
            ms=3.8,
            mew=0.9,
            elinewidth=0.7,
        )
    ax.axvline(7.1, color=fs.GREY, lw=0.6, ls=":")
    ax.text(
        4.9,
        62,
        "PSF Flat",
        color=DARK["PSF Flat"],
        size=7.5,
        weight="bold",
        ha="center",
    )
    ax.text(12.6, 62, "SAP", color=DARK["SAP"], size=7.5, weight="bold", ha="center")
    ax.plot([], [], "-", color=fs.INK, lw=1.3, label="search")
    ax.plot([], [], "--", color=fs.INK, lw=1.0, label="search and vetting")
    ax.legend(loc="lower right", handlelength=2.1)
    ax.set(
        xscale="log",
        xlim=(3, 60),
        ylim=(-2, 104),
        xlabel="Expected S/N",
        ylabel="Recovered planets [%]",
    )
    plain_log(ax.xaxis, [3, 5, 7, 10, 20, 50])
    tag(ax, "c", y=0.965)
    return fig


def vetting(x, s, c, record):
    """Scores of planets, binaries and false alarms, and what vetting keeps of each."""
    s, c = s.set_index(["product", "signal"]), c.set_index(["product", "control"])
    fig = fs.plt.figure(figsize=(fs.PAGE, 3.2))
    outer = fig.add_gridspec(1, 2, width_ratios=[1.08, 1], wspace=0.03)
    left, right = (
        outer[0].subgridspec(2, 1, hspace=0.0),
        outer[1].subgridspec(2, 1, height_ratios=[6, 3.4], hspace=0.05),
    )
    bins = np.arange(-13, 9.01, 0.4)
    first = None
    for i, name in enumerate(COLOUR):
        ax = fig.add_subplot(left[i], sharex=first)
        first = first or ax
        g = x[x["product"] == name]
        share = {
            k: np.histogram(v.clip(bins[0], bins[-1] - 1e-6), bins)[0] / len(v) * 100
            for k, v in g.groupby("kind").score_above_threshold
        }
        ax.axvspan(bins[0], 0, color="#f4f4f4", lw=0, zorder=0)
        ax.stairs(share["false alarm"], bins, fill=True, color="#b5b5b5", lw=0)
        ax.stairs(
            share["injected planet"],
            bins,
            fill=True,
            color=COLOUR[name],
            alpha=0.45,
            lw=0,
        )
        ax.stairs(share["known planet"], bins, color=DARK[name], lw=1.1)
        ax.stairs(share["binary"], bins, color=fs.INK, lw=0.9, ls=(0, (3, 1.5)))
        ax.axvline(0, color=fs.INK, lw=0.8)
        top = {"PSF Flat": 27, "SAP": 27}[name]
        ax.set(xlim=(bins[0], bins[-1]), ylim=(0, top), ylabel="Signals [%]")
        ax.yaxis.set_major_locator(MultipleLocator(10))
        tag(ax, "ab"[i], name, COLOUR[name], y=0.95, gap=0.04, weight="bold")
        if i == 0:
            ax.tick_params(labelbottom=False)
            ax.text(
                -0.35, 25.6, "rejected", ha="right", va="top", size=7, color=fs.GREY
            )
            ax.text(0.35, 25.6, "passed", ha="left", va="top", size=7, color=fs.GREY)
    first.text(
        -5.6,
        8.4,
        "unidentified signals",
        color="#6e6e6e",
        size=7,
        ha="right",
        path_effects=HALO,
    )
    first.text(
        -9.6,
        2.6,
        "eclipsing binaries",
        color=fs.INK,
        size=7,
        ha="center",
        path_effects=HALO,
    )
    first.text(
        5.5,
        6.6,
        "injected\nplanets",
        color=COLOUR["PSF Flat"],
        size=7,
        ha="left",
        path_effects=HALO,
        linespacing=1.0,
    )
    first.text(
        4.35,
        14.0,
        "known planets",
        color=DARK["PSF Flat"],
        size=7,
        ha="left",
        path_effects=HALO,
    )
    ax.set_xlabel("Vetting score above the threshold")

    signals = [("Injected planets", "planet"), ("Known Kepler planets", "known_planet"), ("Injected blended EBs", "blended_eclipsing_binary"),
               ("Injected EBs", "eclipsing_binary"), ("Leaked Kepler EBs", "contamination_eclipsing_binary"), ("Gaia EB candidates", "real_eclipsing_binary")]  # fmt: skip
    survey = {
        p: (
            record[p]["curves_first_tests"],
            record[p]["curves_passed"],
            record[p]["light_curves"],
        )
        for p in COLOUR
    }
    controls = [
        ("Survey", None),
        ("Scrambled", "control_scrambled"),
        ("Inverted", "control_inverted"),
    ]
    for panel, (rows, table, size) in enumerate(
        ((signals, s, "detected"), (controls, c, "light_curves"))
    ):
        ax = fig.add_subplot(right[panel])
        for i, (_, key) in enumerate(rows):
            if i % 2 == 0:
                ax.axhspan(i - 0.5, i + 0.5, color="#f4f4f4", lw=0, zorder=0)
            for name, shift in zip(COLOUR, (-0.17, 0.17)):
                if key is None:
                    first, kept, total = survey[name]
                elif (name, key) in table.index:
                    first, kept, total = table.loc[
                        (name, key), ["first_tests", "passed", size]
                    ]
                else:
                    continue
                before, _ = wilson(first, total)
                ax.plot(
                    before,
                    i + shift,
                    MARK[name],
                    mfc="white",
                    mec=COLOUR[name],
                    ms=3.6,
                    mew=0.8,
                    zorder=3,
                )
                p, e = wilson(kept, total)
                ax.plot(
                    [0, float(p)],
                    [i + shift] * 2,
                    color=COLOUR[name],
                    lw=0.6,
                    alpha=0.5,
                )
                ax.errorbar(
                    p,
                    i + shift,
                    xerr=e.reshape(2, 1),
                    fmt=MARK[name],
                    color=COLOUR[name],
                    ms=4,
                    mew=0,
                    elinewidth=1,
                    zorder=4,
                )
                ax.text(
                    1.015,
                    i + 1.3 * shift,
                    f"{float(p):.1f}% of {thin(int(total))}",
                    transform=ax.get_yaxis_transform(),
                    va="center",
                    size=6,
                    color=DARK[name],
                )
        ax.set(ylim=(len(rows) - 0.5, -0.5), xlim=(0, 101) if panel == 0 else (0, 30))
        ax.set_yticks(range(len(rows)), [label for label, _ in rows])
        ax.yaxis.set_minor_locator(NullLocator())
        ax.tick_params(axis="y", length=0, which="both")
        ax.set_xlabel(
            "Signals that passed vetting [%]"
            if panel == 0
            else "Light curves with a signal after vetting [%]",
            labelpad=1.5,
        )
        tag(ax, "cd"[panel], x=0.93, y=0.115 if panel == 0 else 0.96)
    return fig


def bootstrap(family, numerator, denominator):
    """95% percentile interval for a ratio of sums, resampling whole parent apertures."""
    sample = (
        pd.DataFrame(dict(family=family, n=numerator, d=denominator))
        .groupby("family")
        .sum()
        .to_numpy()
    )
    if not len(sample):
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(20261226)
    totals = np.vstack(
        [
            sample[rng.integers(len(sample), size=(50, len(sample)))].sum(axis=1)
            for _ in range(20)
        ]
    )
    ratios = totals[:, 0] / totals[:, 1]
    n, d = sample.sum(axis=0)
    return n / d, *np.quantile(ratios, [0.025, 0.975])


def localization(m, k, t):
    """Two signals on the sky, the accuracy on KOIs of known hosts, and what is kept by distance and S/N."""
    fig = fs.plt.figure(figsize=(fs.PAGE, 2.3))
    grid = fig.add_gridspec(1, 4, width_ratios=[1.0, 1.0, 0.98, 0.98])
    maps = [grid[0], grid[1]]
    colours = LinearSegmentedColormap.from_list(
        "snr", ["#ffffff", "#d9efe9", "#7cc7b8", fs.TEAL, "#00503f", "#012b22"]
    )
    for i, tag_ in enumerate(("on", "off")):
        ax = fig.add_subplot(maps[i])
        axis, z = m["axis"], m[f"{tag_}_snr"].clip(0)
        edge = np.r_[axis - 0.25, axis[-1] + 0.25]
        ax.pcolormesh(edge, edge, z / z.max(), cmap=colours, rasterized=True)
        stars = m[f"{tag_}_stars"]
        near = stars[(np.abs(stars[:, 0]) < 13.6) & (np.abs(stars[:, 1]) < 13.6)]
        own = np.hypot(near[:, 0], near[:, 1]).argmin()
        others = np.delete(near, own, axis=0)
        ax.scatter(
            others[:, 0],
            others[:, 1],
            s=3.4 * (21.5 - others[:, 4]).clip(0.6),
            fc="white",
            ec=fs.INK,
            lw=0.6,
            zorder=4,
        )
        ax.plot(
            *near[own][:2],
            "*",
            color=COLOUR["SAP"],
            ms=8.5,
            mec="white",
            mew=0.6,
            zorder=5,
        )
        ax.plot(*m[f"{tag_}_at"], "+", color="#d6006e", ms=6, mew=1.1, zorder=6)
        ax.set(
            xlim=(14, -14),
            ylim=(-14, 14),
            aspect="equal",
            xlabel="East offset [arcsec]",
        )
        ax.xaxis.set_major_locator(MultipleLocator(10))
        ax.yaxis.set_major_locator(MultipleLocator(10))
        tag(
            ax,
            "ab"[i],
            "On its star" if tag_ == "on" else "From Kepler-11",
            y=0.965,
            gap=0.075,
        )
        if i:
            ax.tick_params(labelleft=False)
        else:
            ax.set_ylabel("North offset [arcsec]")

    ax = fig.add_subplot(grid[2])
    for name, lane in (("PSF Flat", "psf_flat"), ("SAP", "sap_flat")):
        g = k[k.lane == lane]
        ax.plot(
            g.pixel_snr,
            g.error,
            MARK[name],
            ms=2.1,
            color=COLOUR[name],
            alpha=0.45,
            mew=0,
            rasterized=True,
        )
    edges = np.array([4, 7, 10, 15, 22, 35, 60, 100, 200, 1000])
    groups = [
        k[(k.pixel_snr >= u) & (k.pixel_snr < v)] for u, v in zip(edges, edges[1:])
    ]
    ax.plot(
        [g.pixel_snr.median() for g in groups],
        [g.error.median() for g in groups],
        "-o",
        color=fs.INK,
        mfc="white",
        ms=3.6,
        mew=0.9,
        lw=1.1,
    )
    ax.axhline(3.98, color=fs.GREY, lw=0.7, ls=":")
    ax.text(
        900, 4.3, "one Kepler pixel", ha="right", va="bottom", size=6.5, color=fs.GREY
    )
    ax.text(4.6, 0.0135, "median", size=7, path_effects=HALO)
    ax.set(
        xscale="log",
        yscale="log",
        xlim=(4, 1000),
        ylim=(0.01, 12),
        xlabel="S/N in the pixels",
        ylabel="Distance from the host [arcsec]",
    )
    plain_log(ax.xaxis, [5, 10, 30, 100, 300, 1000])
    plain_log(ax.yaxis, [0.01, 0.1, 1, 10])
    tag(ax, "c", y=0.965, x=0.03)

    ax = fig.add_subplot(grid[3])
    edges = np.array([0.3, 1, 2, 3, 4, 6, 10, 25])
    here = 0.19  # where the source itself is drawn
    groups = [
        ("injected, S/N 5--10", t[t.injected_snr < 10], "o", "#8fd6c3"),
        ("injected, S/N > 10", t[t.injected_snr >= 10], "o", "#00705a"),
        ("KOIs", k, "s", "#7a3fa0"),
    ]
    for step, (label, g, mark, colour) in enumerate(groups):
        koi = label == "KOIs"
        at, away = (g, g) if koi else (g[g.at_star], g[~g.at_star])
        bins = [
            away[(away.separation_arcsec >= u) & (away.separation_arcsec < v)]
            for u, v in zip(edges, edges[1:])
        ]
        rates = [
            bootstrap(
                b.parent_kic,
                (b.host_localization if koi and i == 0 else b.localization)
                .eq("ON_STAR")
                .astype(int),
                1,
            )
            for i, b in enumerate([at, *bins])
        ]
        p, low, high = 100 * np.array(rates).T
        e = np.maximum(0, np.array([p - low, high - p]))
        x = np.array([here] + [b.separation_arcsec.median() for b in bins]) * (
            1 + 0.09 * (step - 1)
        )
        ax.errorbar(
            x,
            p,
            e,
            fmt=mark,
            color=colour,
            mfc="white",
            ms=3.8,
            mew=1.0,
            elinewidth=0.8,
            label=label.replace("--", "\u2013"),
        )
    ax.axvspan(0.13, 0.27, color="#efefef", lw=0, zorder=0)
    ax.set(
        xscale="log",
        xlim=(0.13, 25),
        ylim=(-4, 104),
        xlabel="Source distance [arcsec]",
        ylabel="Attributed to the star [%]",
    )
    ax.xaxis.set_major_locator(FixedLocator([here, 0.5, 1, 2, 5, 10, 20]))
    ax.xaxis.set_major_formatter(
        FuncFormatter(lambda v, _: "0" if v < 0.25 else f"{v:g}")
    )
    ax.xaxis.set_minor_locator(NullLocator())
    ax.legend(loc="upper right", bbox_to_anchor=(1.0, 0.9), handletextpad=0.2)
    tag(ax, "d", y=0.965, x=0.9)
    return fig


def reference_arrays(catalogue, name):
    with np.load(
        Path(catalogue) / f"v3/reference/{name}.npz", allow_pickle=False
    ) as data:
        return dict(data)


def figures(catalogue=CATALOGUE, folder=None):
    """The six figures, each as PDF and PNG."""
    folder = Path(folder or Path(catalogue).parent / "figures")
    folder.mkdir(parents=True, exist_ok=True)
    h, record = holdout(catalogue), stages(catalogue)
    drawn = {
        "pipeline": lambda: pipeline(record),
        "example": lambda: example(
            reference_arrays(catalogue, "example"), depths(catalogue)
        ),
        "periods": lambda: periods(*period_data(catalogue)),
        "efficiency": lambda: efficiency(h["planets"], h["fits"]),
        "vetting": lambda: vetting(h["scores"], h["signals"], h["controls"], record),
        "localization": lambda: localization(
            reference_arrays(catalogue, "sky-maps"),
            kois(catalogue),
            read(catalogue, "calibration/localization-injections").query("feasible"),
        ),
    }
    for name, draw in drawn.items():
        fig = draw()
        fig.savefig(folder / f"{name}.pdf")
        fig.savefig(folder / f"{name}.png", dpi=260)
        plt.close(fig)
        print(folder / f"{name}.pdf", flush=True)


def share(k, n, digits=1):
    return f"{k} of {n} ({100 * k / n:.{digits}f}%)"


def interval(k, n):
    """A share in per cent with its 95% Wilson interval."""
    p, e = wilson(k, n)
    return f"{float(p):.1f} +{float(e[1]):.1f} -{float(e[0]):.1f} ({k} of {n})"


def exact(k, n):
    """A share in per cent with its 95% Clopper-Pearson interval."""
    from scipy.stats import beta

    low = beta.ppf(0.025, k, n - k + 1) if k > 0 else 0.0
    high = beta.ppf(0.975, k + 1, n - k) if k < n else 1.0
    p = k / n
    return f"{100 * p:.1f} +{100 * (high - p):.1f} -{100 * (p - low):.1f} ({k} of {n})"


def development_targets(catalogue):
    """The share of the development set's planets above each first-test threshold, of the planets it was set on: the
    SAP score on all SAP planets, the score with PSF Flat on those with PSF Flat coverage."""
    from calibration import vetting_policy
    from vetter.policy import lane_policy, score_lane

    found = read(catalogue, "calibration/detections")
    found = found[
        (found.partition == "development") & found.origin.isin(vetting_policy.PLANETS)
    ]
    above = {}
    for lane in PRODUCTS:
        for x in vetting_policy.feature_frame(found[found.lane == lane]).to_dict(
            "records"
        ):
            x = {k: None if v != v else v for k, v in x.items()}
            for name in dict.fromkeys((lane, score_lane(lane, x))):
                policy = lane_policy("linear-score", name)
                if all(x[k] is not None for k in policy["weights"]):
                    value = policy["intercept"] + sum(
                        w * x[k] for k, w in policy["weights"].items()
                    )
                    above.setdefault(name, []).append(value >= policy["cut"])
    return {name: f"{100 * np.mean(v):.1f}% of {len(v)}" for name, v in above.items()}


def rediscovered(catalogue, bois):
    """The BOIs with the ephemeris of a confirmed KOI: the host's distance from the source, and its Gaia stars within
    2 arcsec."""
    field = read(catalogue, "reference/koi-field")
    table = read(catalogue, "reference/kois").set_index("kepoi_name")
    stars = read(catalogue, "stars", ["source_id", "ra", "dec"]).set_index("source_id")
    found = []
    for b in bois[bois.kepler_signals.notna()].itertuples():
        for words in map(str.split, b.kepler_signals.split("; ")):
            if words[0] != "KOI" or table.koi_disposition.get(words[1]) != "CONFIRMED":
                continue
            host = table.loc[words[1]]
            ra, dec = stars.loc[b.source_id, ["ra", "dec"]]
            distance = (
                math.hypot(
                    (float(host.ra) - ra) * math.cos(math.radians(dec)),
                    float(host.dec) - dec,
                )
                * 3600
            )
            near = field.loc[field.kic == int(host.kepid), ["east", "north"]].to_numpy()
            found.append(
                (
                    host.kepler_name,
                    int(host.kepid),
                    b.source_id,
                    round(distance, 2),
                    int((np.hypot(near[:, 0], near[:, 1]) < 2).sum()),
                )
            )
    return pd.DataFrame(
        found,
        columns=["planet", "kic", "source_id", "distance_arcsec", "gaia_within_2"],
    ).drop_duplicates("planet")


def inputs(catalogue=CATALOGUE):
    """Archive the search, controls, quarter diagnostics and raw plotting arrays."""
    from calibration import paper_inputs

    v3 = Path(catalogue) / "v3"
    ref = v3 / "reference"
    ref.mkdir(exist_ok=True)
    passing = paper_inputs.sources(v3)
    paper_inputs.mast(ref, passing)
    paper_inputs.kois(v3)
    paper_inputs.quarters(v3)
    np.savez_compressed(ref / "example.npz", **example_data(catalogue))
    np.savez_compressed(ref / "sky-maps.npz", **sky_maps())


def say(section, text, value):
    print(f"{section:<5} {text}: {value}", flush=True)


def numbers(catalogue=CATALOGUE):
    """Every number of Sects. 2 to 4, in the order of the text."""
    curves, inventory = read(catalogue, "curves"), read(catalogue, "sources")
    passed, bois = read(catalogue, "passed"), read(catalogue, "candidates")
    sample_numbers(catalogue, curves, inventory)
    search_numbers(catalogue, curves, inventory, passed)
    localization_numbers(catalogue, inventory, passed)
    boi_numbers(catalogue, bois)
    calib = read(catalogue, "calibration/curves")
    set_numbers(catalogue, calib)
    h, (cases, _, truth) = holdout(catalogue), calibration(catalogue)
    holdout_numbers(catalogue, calib, truth)
    efficiency_numbers(curves, h, cases, truth)
    vetting_numbers(catalogue, calib, h, truth)
    koi_numbers(catalogue, passed, bois)


def sample_numbers(catalogue, curves, inventory):
    """The numbers of Sect. 2: the sample."""
    from localizator import pixel_maps

    # Sect. 2
    say(
        "2",
        "light curves PSF Flat, all",
        ((curves.lane == "psf_flat").sum(), len(curves)),
    )
    kbonus = read(catalogue, "reference/kbonus")
    targets = read(catalogue, "reference/kepler-targets").kic
    say("2", "KBonus sources", len(kbonus))
    say("2", "of them Kepler targets", int(kbonus.kic.isin(targets).sum()))
    done = curves[curves.state == "COMPLETE"]
    say(
        "2",
        "attempted stars, completed stars and completed curves",
        (len(inventory), done.source_id.nunique(), len(done)),
    )
    say(
        "2",
        "apertures, custom",
        (
            inventory.origin_tpf_kic.nunique(),
            inventory.origin_tpf_kic[
                inventory.origin_tpf_kic >= pixel_maps.CUSTOM
            ].nunique(),
        ),
    )
    say(
        "2",
        "G median, 5% and 95%",
        inventory.G.quantile([0.5, 0.05, 0.95]).round(2).tolist(),
    )
    known = inventory.teff_gspphot.notna() & inventory.logg_gspphot.notna()
    say(
        "2",
        "parallax S/N below 10, of the sources with parameters",
        f"{100 * (inventory.parallax_snr[known] < 10).mean():.1f}%",
    )
    say(
        "2",
        "sources without Gaia parameters",
        share(int((~known).sum()), len(inventory)),
    )


def search_numbers(catalogue, curves, inventory, passed):
    """The numbers of Sects. 3.1 to 3.3: the light curves, the search and vetting."""
    from calibration.sample_builder import config
    from photometry.star_share import SHARE_SCALE, expected_flux

    # Sect. 3
    windows = json.loads(
        (ROOT / config()["photometry"]["field_artifact_epochs"]).read_text()
    )["windows_bkjd"]
    windows = np.array(windows, float)
    say(
        "3.1",
        "masked windows, days",
        (len(windows), round(float(np.sum(windows[:, 1] - windows[:, 0])), 1)),
    )
    sap = curves[curves.lane == "sap_flat"]
    say("3.1", "SAP light curves without usable data, not flattened or normalized", (int(sap.error.str.startswith("No quarter holds").sum()),
        int((sap.state == "ERROR").sum() - sap.error.str.startswith("No quarter holds").sum()), f"{100 * (sap.state == 'ERROR').mean():.1f}%"))  # fmt: skip
    d = depths(catalogue)
    d = d[
        (d.mes_psf > 12)
        & (d.mes_sap > 12)
        & (d.depth_ppt_psf > 0)
        & (d.depth_ppt_sap > 0)
        & d.share.notna()
    ]
    ratio = d.depth_ppt_sap / d.depth_ppt_psf
    say("3.1", "BOI signals in both products with MES > 12", len(d))
    say(
        "3.1",
        "SAP / PSF Flat depth, s > 0.4 and s < 0.2",
        (
            round(ratio[d.share > 0.4].median(), 2),
            round(ratio[d.share < 0.2].median(), 2),
        ),
    )
    q = passed[
        passed.boi
        & (passed.localization == "ON_STAR")
        & (passed.pixel_snr_at_star > 10)
    ].copy()
    q["ratio"] = q.pixel_drop / q.expected_drop
    members = d.melt(
        id_vars=["source_id", "share"],
        value_vars=["signal_id_psf", "signal_id_sap"],
        value_name="signal_id",
    )
    members["lane"] = members.variable.str[-3:] + "_flat"
    q = q.merge(members, on=["lane", "source_id", "signal_id"], validate="1:1")
    q = q.merge(inventory[["source_id", "G", "bp_rp"]], on="source_id", validate="m:1")
    flux = np.array([expected_flux(g, c) for g, c in zip(q.G, q.bp_rp)])
    q["aligned"] = q.pixel_drop / (q.m_depth_ppt * 1e-3 * SHARE_SCALE * flux)
    for col in ("ratio", "aligned"):
        say(
            "3.1",
            f"pixel drop / expected ({col}), SAP and PSF Flat at s < 0.2",
            (
                round(q[q.lane == "sap_flat"][col].median(), 3),
                round(q[(q.lane == "psf_flat") & (q.share < 0.2)][col].median(), 3),
            ),
        )
    density = inventory.search_density_solar
    say(
        "3.2",
        "sources whose shortest period is above 0.5 d",
        f"{100 * (0.25 / np.sqrt(density) > 0.5).mean():.1f}%",
    )
    rows = survey(catalogue)
    say("3.3", "unresolved detections", len(read(catalogue, "held", ["lane"])))
    for lane, name in PRODUCTS.items():
        of = rows[rows.lane == lane]
        say("3.2", f"detections {name}", len(of))
        say(
            "3.3",
            f"first two tests, all five {name}",
            (
                int(of["first"].sum()),
                int(of.passed.sum()),
                f"{100 * of.passed.mean():.1f}%",
            ),
        )
    say(
        "3.3",
        "passed without the first test (a quantity unavailable)",
        share(int(passed.score.isna().sum()), len(passed)),
    )


def localization_numbers(catalogue, inventory, passed):
    """The numbers of Sect. 3.4 on the localization."""
    from calibration.paper_inputs import parent_quarters
    from localizator import pixel_maps

    # Sect. 3.4: MAST's lists of TPFs, and the localizer's maps
    stars = inventory[
        inventory.source_id.isin(passed.source_id)
        & (inventory.origin_tpf_kic < pixel_maps.CUSTOM)
    ].drop_duplicates("source_id")
    own = parent_quarters(Path(catalogue) / "v3/reference/mast-lc.csv.gz")
    quarters = [
        (parent, int(q))
        for parent, observed in zip(stars.origin_tpf_kic, stars.kbonus_quarters)
        for q in observed.split(",")
        if int(q) > 0
    ]
    say(
        "3.4",
        "quarters of the passing signals' stars without their parent's TPF",
        share(sum(q not in own[parent] for parent, q in quarters), len(quarters)),
    )
    maps = read(catalogue, "calibration/localization-quarters")
    alternate = maps[maps.alternate].merge(
        passed[["lane", "signal_id", "source_id"]],
        on=["lane", "signal_id"],
        validate="m:1",
    )
    say(
        "3.4",
        "alternate maps, unique source-quarters, stars",
        (
            len(alternate),
            len(alternate.drop_duplicates(["source_id", "quarter"])),
            alternate.source_id.nunique(),
        ),
    )
    say(
        "3.4",
        "noise of the empty phases over the formal errors, median",
        round(float(maps.noise_over_errors[maps.empty_phases >= 6].median()), 2),
    )
    say(
        "3.4",
        "shift of the quarters' coordinates, median pixels",
        round(
            float(maps.shift_pixels.median()),
            3,
        ),
    )
    for lane, name in PRODUCTS.items():
        say(
            "3.4",
            f"verdicts {name}",
            passed[passed.lane == lane].localization.value_counts().to_dict(),
        )
    say("3.4", "verdicts", passed.localization.value_counts().to_dict())
    weak = passed[passed.localization == "NOT_SEEN"]
    say("3.4", "not seen with peak S/N at least four", int((weak.pixel_snr >= 4).sum()))
    say(
        "3.4",
        "not seen, expected below S/N 4",
        f"{100 * (weak.expected_drop / weak.pixel_drop_error < 4).mean():.0f}%",
    )


def boi_numbers(catalogue, bois):
    """The numbers of Sect. 3.4 on the BOIs."""
    members = read(catalogue, "boi-members")
    flags = members.groupby("boi_id")[members.filter(regex="^flag_").columns].any()
    say("3.4", "BOIs by review flag", flags.sum().to_dict())
    say("3.4", "distinct BOIs flagged", int(flags.any(axis=1).sum()))
    say(
        "3.4",
        "most alternate eclipse matches in one BOI product",
        int(members.eclipse_alternate.max()),
    )
    say("3.4", "BOIs with two on-source products", len(depths(catalogue)))
    say(
        "3.4",
        "BOIs at the 999 ppt depth limit",
        int((bois.depth_ppt >= 999 - 1e-6).sum()),
    )
    rows = survey(catalogue)
    say("3.4", "BOIs, stars, in both products, stars with more than one", (len(bois), bois.source_id.nunique(),
        int(bois.lanes.str.contains(r"\+").sum()), int((bois.source_id.value_counts() > 1).sum())))  # fmt: skip
    single = bois[~bois.lanes.str.contains(r"\+")]
    pairs = single[single.lane == "psf_flat"].merge(
        single[single.lane == "sap_flat"], on="source_id", suffixes=("_psf", "_sap")
    )
    pairs["difference"] = abs(pairs.period_psf / pairs.period_sap - 1)
    phase = (pairs.t0_psf - pairs.t0_sap) % pairs.period_psf
    pairs = pairs[
        (pairs.difference < 0.01)
        & (
            np.minimum(phase, pairs.period_psf - phase)
            < np.maximum(pairs.tdur_psf, pairs.tdur_sap)
        )
    ]
    say(
        "3.4",
        "stars with one BOI in each product, periods within 1%, same transit times",
        (len(pairs), pairs.difference.round(4).tolist()),
    )
    planets = rediscovered(catalogue, bois)
    say(
        "3.4",
        "rediscovered confirmed planets, the hosts' largest distance",
        (planets.planet.tolist(), planets.distance_arcsec.max()),
    )
    hosts = planets.drop_duplicates("kic")
    say(
        "3.4",
        "their hosts, with two Gaia stars within 2 arcsec",
        (int((hosts.gaia_within_2 >= 2).sum()), len(hosts)),
    )
    for lane, name in PRODUCTS.items():
        of = rows[rows.lane == lane]
        long, short = of.period > 200, of.period < 10
        say("3.4", f"{name}: detections above 200 d; of them passed; below 10 d passed",
            (f"{100 * long.mean():.0f}%", f"{100 * of.passed[long].mean():.2f}%", f"{100 * of.passed[short].mean():.1f}%"))  # fmt: skip
    say("3.4", "BOIs above 200 d", share(int((bois.period > 200).sum()), len(bois)))
    say(
        "3.4",
        "BOIs at 300-340 d, 360-410 d, 410-460 d",
        [
            int(bois.period.between(u, v).sum())
            for u, v in ((300, 340), (360, 410), (410, 460))
        ],
    )
    twins = bois.merge(bois, on="source_id", suffixes=("", "_b"))
    twins = twins[
        (twins.boi_id < twins.boi_id_b)
        & (abs(twins.period - twins.period_b) < 0.001 * twins.period)
    ]
    offset = ((twins.t0_b - twins.t0) / twins.period) % 1
    say(
        "3.4",
        "stars with two BOIs of one period (0.1%) at different transit times; their phase offsets",
        (twins.source_id.nunique(), sorted(offset.round(2).tolist())),
    )
    say(
        "3.4",
        "BOI signals with MES of 190-200 and above 200, by product",
        rows[rows.boi]
        .groupby("lane")
        .mes.agg(lambda m: (int(m.between(190, 200).sum()), int((m > 200).sum())))
        .to_dict(),
    )


def set_numbers(catalogue, calib):
    """The numbers of Sect. 4.1: the calibration sets."""

    # Sect. 4
    groups = {
        "Injected planets": ["synthetic_planet", "hz_planet"], "Confirmed Kepler planets": ["known_planet"], "Injected EBs": ["synthetic_binary"],
        "Injected blended EBs": ["synthetic_blend"], "Gaia DR3 EB candidates": ["real_binary"], "Leaked signals": ["contamination"],
        "Not injected": ["control_original"], "Scrambled": ["control_scrambled"], "Inverted": ["control_inverted", "control_inverted_binary", "control_inverted_flare"],
        "Artifacts": [k for k in calib.kind.unique() if k.startswith("artifact")] + ["control_artifact"],
        "Other tests": ["control_empty", "control_flat", "control_sparse", "control_white", "validated_boi"],
    }  # fmt: skip
    for label, kinds in groups.items():
        say(
            "4.1",
            label,
            calib[calib.kind.isin(kinds)]
            .groupby(["lane", "partition"])
            .size()
            .to_dict(),
        )
    say("4.1", "total", calib.groupby(["lane", "partition"]).size().to_dict())
    say(
        "4.1",
        "inverted SAP of EBs and flaring stars",
        calib[calib.kind.isin(["control_inverted_binary", "control_inverted_flare"])]
        .groupby("partition")
        .size()
        .to_dict(),
    )
    same = read(catalogue, "calibration/unchanged")
    if not same.flux_sha256.eq(same.original_flux_sha256).all():
        raise ValueError("Scrambled control exclusion without a matching original")
    for lane in PRODUCTS:
        say("4.1", f"unchanged scrambled {lane}", int((same.lane == lane).sum()))


def held_out_apertures(calib):
    """Exclude any parent used by either December training set or by the November SAP benchmark."""
    family = calib.parent_tpf.astype(str).str.removeprefix("kic")
    development = calib.partition.eq("development")
    exposed = family[development | calib.prior_sap]
    return calib[calib.partition.eq("holdout") & ~family.isin(exposed)]


def aperture_check(calib, truth):
    """Sensitivity to shared apertures. The historical evaluation labels stay unchanged."""
    strict = held_out_apertures(calib)
    rows = truth.merge(
        strict[["lane", "case_id", "kic"]], on=["lane", "case_id"], validate="m:1"
    )
    known = (
        rows[rows.kind.eq("known_planet") & rows.outcome.eq("exact")]
        .groupby(["kic", "signal"])
        .passed.any()
    )
    say("4.2", "holdout curves with no earlier development aperture", len(strict))
    say(
        "4.2",
        "known planets retained without those apertures",
        share(int(known.sum()), len(known)),
    )
    detected = rows[
        rows.detectable
        & rows.origin.eq("planet")
        & rows.kind.isin(["synthetic_planet", "hz_planet"])
    ]
    for lane, name in PRODUCTS.items():
        p = detected[detected.lane == lane]
        say(
            "4.2",
            f"vetted of detectable without those apertures, {name}",
            share(int(p.passed.sum()), len(p)),
        )


def holdout_numbers(catalogue, calib, truth):
    """The numbers of Sect. 4.2: the development and holdout sets."""
    from calibration import transit_gate

    say(
        "4.2",
        "development planets above the first test's threshold",
        development_targets(catalogue),
    )
    say(
        "4.2",
        "third test: development planets lost; fifth: injected planets lost",
        (transit_gate.LOSS, transit_gate.SHAPE_LOSS),
    )
    aperture_check(calib, truth)
    calib["tpf"] = calib.parent_tpf.astype(str).str.removeprefix("kic")
    overlap = calib.partition.eq("holdout") & calib.tpf.isin(
        calib.tpf[calib.partition.eq("development")]
    )
    say(
        "4.2",
        "shared parent TPFs and affected holdout curves, both products",
        (calib.tpf[overlap].nunique(), int(overlap.sum())),
    )
    every = calib.groupby(["lane", "tpf"]).partition.nunique()
    shared = {k for k, v in every.items() if v > 1}
    mixed = {
        (lane, c)
        for lane, c, t in zip(calib.lane, calib.case_id, calib.tpf)
        if (lane, t) in shared and lane
    }
    for lane, name in PRODUCTS.items():
        c = calib[(calib.lane == lane) & (calib.partition == "holdout")]
        say(
            "4.2",
            f"holdout light curves whose TPF also has development ones, {name}",
            share(int(sum(k in mixed for k in zip(c.lane, c.case_id))), len(c)),
        )
        t = truth[(truth.lane == lane) & truth.inside_range & truth.enough_transits]
        out = np.array([k not in mixed for k in zip(t.lane, t.case_id)])
        for label, kinds in (
            ("injected", ["synthetic_planet", "hz_planet"]),
            ("known", ["known_planet"]),
        ):
            g = t[t.kind.isin(kinds)]
            o = out[t.kind.isin(kinds).to_numpy()]
            d, r = g[g.detectable], g[g.recovered]
            od, orr = o[g.detectable.to_numpy()], o[g.recovered.to_numpy()]
            say("4.2", f"  {name} {label}: recovered of detectable, passed of recovered, without them (percentage points)",
                (round(100 * (d.recovered[od].mean() - d.recovered.mean()), 2), round(100 * (r.passed[orr].mean() - r.passed.mean()), 2)))  # fmt: skip


def efficiency_numbers(curves, h, cases, truth):
    """The numbers of Sect. 4.3: the search efficiency."""
    p = h["planets"]
    for name in COLOUR:
        s = p[(p["product"] == name) & p.detectable]
        say(
            "4.3",
            f"recovered of the detectable planets, {name}",
            interval(int(s.recovered.sum()), len(s)),
        )
        say("4.3", f"vetted, {name}", interval(int(s.passed.sum()), len(s)))
        for key, fit in h["fits"][name].items():
            say("4.3", f"{name} {key}: S/N at 50% and 90%, a, b, c", [round(fit["snr_at_50pct"], 2), fit["snr_at_50pct_interval"], round(fit["snr_at_90pct"], 2),
                fit["snr_at_90pct_interval"], round(fit["a"], 2), round(fit["b"], 3), round(fit["c"], 3)])  # fmt: skip
        bins = [(0.5, 1), (1, 10), (10, 50), (50, 100), (100, 200), (200, 500)]
        say("4.3", f"{name} search and vetted by period", [(a, b, f"{100 * s.recovered[s.period_days.between(a, b)].mean():.1f}", f"{100 * s.passed[s.period_days.between(a, b)].mean():.1f}",
            int(s.period_days.between(a, b).sum())) for a, b in bins])  # fmt: skip
    weighted = truth[
        truth.detectable
        & truth.kind.isin(["synthetic_planet", "hz_planet"])
        & (truth.origin == "planet")
    ]
    for lane, name in PRODUCTS.items():
        w = weighted[(weighted.lane == lane) & (weighted.weight > 0)]
        family = w.case_id.map(
            cases[cases.lane == lane].set_index("case_id").parent_tpf
        )
        rate, low, high = bootstrap(family, w.weight * w.recovered, w.weight)
        say(
            "4.3",
            f"positive weights, effective sample and bootstrap interval (%), {name}",
            (
                len(w),
                round(w.weight.sum() ** 2 / w.weight.pow(2).sum()),
                round(low * 100, 1),
                round(high * 100, 1),
            ),
        )
        say(
            "4.3",
            f"recovered, weighted by the occurrence rates, {name}",
            f"{100 * rate:.1f}%",
        )
    w = weighted[weighted.lane == "sap_flat"]
    psf = set(curves.source_id[curves.lane == "psf_flat"])
    has = w.case_id.map(
        cases[cases.lane == "sap_flat"].set_index("case_id").source_id
    ).isin(psf)
    say("4.3", "SAP recovered with and without PSF Flat photometry", (f"{100 * (w.outcome[has] == 'exact').mean():.1f}% of {int(has.sum())}",
        f"{100 * (w.outcome[~has] == 'exact').mean():.1f}% of {int((~has).sum())}"))  # fmt: skip


def vetting_numbers(catalogue, calib, h, truth):
    """The numbers of Sect. 4.4: vetting."""
    s = h["signals"].set_index(["product", "signal"])
    for name in COLOUR:
        for label in ("planet", "known_planet"):
            r = s.loc[(name, label)]
            say("4.4", f"{name} {label}: passed of the recovered; rejected by the last three tests", (exact(int(r.passed), int(r.detected)),
                f"{100 * (r.first_tests - r.passed) / r.detected:.1f}%"))  # fmt: skip
        for label in (
            "eclipsing_binary",
            "blended_eclipsing_binary",
            "contamination_eclipsing_binary",
            "real_eclipsing_binary",
        ):
            if (name, label) in s.index:
                r = s.loc[(name, label)]
                say(
                    "4.4",
                    f"{name} {label} passed",
                    share(int(r.passed), int(r.detected), 0),
                )
    kic = calib.set_index(["lane", "case_id"]).kic
    k = truth[(truth.kind == "known_planet") & (truth.outcome == "exact")]
    k = k.assign(kic=[kic[x] for x in zip(k.lane, k.case_id)])
    say(
        "4.4",
        "known planets found in either product, passed in either",
        share(
            len(set(zip(k.kic[k.passed], k.signal[k.passed]))),
            len(set(zip(k.kic, k.signal))),
        ),
    )
    exposed = calib[
        (calib.kind == "known_planet")
        & (calib.partition == "holdout")
        & calib.prior_sap
    ]
    unseen = k[~k.kic.isin(exposed.kic)]
    say(
        "4.4",
        "SAP holdout hosts used previously",
        (
            exposed.kic.nunique(),
            calib[
                (calib.kind == "known_planet")
                & (calib.partition == "holdout")
                & (calib.lane == "sap_flat")
            ].kic.nunique(),
        ),
    )
    say(
        "4.4",
        "excluding previously processed hosts, passed in either product",
        share(
            len(set(zip(unseen.kic[unseen.passed], unseen.signal[unseen.passed]))),
            len(set(zip(unseen.kic, unseen.signal))),
        ),
    )
    c = h["controls"].set_index(["product", "control"])
    record = stages(catalogue)
    for name in COLOUR:
        for control in ("control_original", "control_scrambled", "control_inverted"):
            r = c.loc[(name, control)]
            say("4.4", f"{name} {control}: first two, all tests; above 10 d", (exact(int(r.first_tests), int(r.light_curves)), exact(int(r.passed), int(r.light_curves)),
                share(int(r.passed_above_10d), int(r.light_curves))))  # fmt: skip
        r = record[name]
        say(
            "4.4",
            f"{name} survey light curves with a passing signal; above 10 d",
            (
                share(r["curves_passed"], r["light_curves"]),
                share(r["curves_passed_above_10d"], r["light_curves"]),
            ),
        )
    scrambled = read(catalogue, "calibration/detections")
    for kind in ("control_inverted_binary", "control_inverted_flare"):
        cases = calib[
            (calib.kind == kind)
            & (calib.partition == "holdout")
            & (calib.lane == "sap_flat")
        ]
        kept = scrambled[
            (scrambled.lane == "sap_flat")
            & scrambled.case_id.isin(cases.case_id)
            & scrambled.vetting_state.eq("KEPT")
        ]
        say("4.4", kind, share(kept.case_id.nunique(), len(cases)))
    ids = set(
        zip(
            calib.lane[calib.kind == "control_scrambled"],
            calib.case_id[calib.kind == "control_scrambled"],
        )
    )
    scrambled = scrambled[
        [k in ids for k in zip(scrambled.lane, scrambled.case_id)]
        & (scrambled.origin == "unexplained")
    ]
    scrambled = scrambled[scrambled.vetting_state.eq("KEPT")]
    long = scrambled[scrambled.det_period >= 10]
    say(
        "4.4",
        "scrambled, both sets: passing signals above 10 d, of them MES below 8",
        (len(long), int((long.det_mes < 8).sum())),
    )


def koi_numbers(catalogue, passed, bois):
    """The numbers of Sect. 4.5: the localization tests."""
    # Sect. 4.5
    koi = kois(catalogue)
    say("4.5", "KOI test signals, KOIs", (len(koi), koi.koi.nunique()))
    say(
        "4.5",
        "distance from the host: median, 90%",
        (round(koi.error.median(), 2), round(koi.error.quantile(0.9), 2)),
    )
    say(
        "4.5",
        "host identified",
        share(int((koi.host_localization == "ON_STAR").sum()), len(koi), 0),
    )
    table = read(catalogue, "reference/kois").set_index("kepoi_name")
    missed = koi[koi.host_localization != "ON_STAR"].koi.map(table.kepid).unique()
    field = read(catalogue, "reference/koi-field")
    close = field[field.kic.isin(missed)].merge(
        field[field.nearest], on="kic", suffixes=("", "_host"), validate="m:1"
    )
    apart = np.hypot(close.east - close.east_host, close.north - close.north_host)
    companions = close.kic[(apart < 2.2) & ~close.nearest].nunique()
    say(
        "4.5",
        "hosts not identified, of them with a Gaia companion within 2.2 arcsec",
        (len(missed), companions),
    )
    near = koi.separation_arcsec < 3
    say("4.5", "source accepted within 3 arcsec of the host, beyond", (share(int((koi.localization[near] == "ON_STAR").sum()), int(near.sum()), 0),
        share(int((koi.localization[~near] == "ON_STAR").sum()), int((~near).sum()), 0)))  # fmt: skip
    trials = read(catalogue, "calibration/localization-injections")
    say(
        "4.5",
        "all injections, above flux limit, parents",
        (len(trials), int((~trials.feasible).sum()), trials.parent_kic.nunique()),
    )
    trials = trials[trials.feasible]
    at, away = trials[trials.at_star], trials[~trials.at_star]
    say("4.5", "injected signals", len(trials))
    for label, group in (
        ("source below 10", at[at.injected_snr < 10]),
        ("source at least 10", at[at.injected_snr >= 10]),
        ("neighbour beyond 3 arcsec", away[away.separation_arcsec > 3]),
        ("neighbour within 2 arcsec", away[away.separation_arcsec < 2]),
    ):
        say(
            "4.5",
            f"attributed injections, {label}",
            (int(group.localization.eq("ON_STAR").sum()), len(group)),
        )
    say("4.5", "at the source, attributed: S/N 5-10, above 10", (f"{100 * (at.localization[at.injected_snr < 10] == 'ON_STAR').mean():.1f}%",
        f"{100 * (at.localization[at.injected_snr >= 10] == 'ON_STAR').mean():.1f}%"))  # fmt: skip
    say("4.5", "at a neighbour, attributed: beyond 3 arcsec, within 2", (f"{100 * (away.localization[away.separation_arcsec > 3] == 'ON_STAR').mean():.3f}%",
        f"{100 * (away.localization[away.separation_arcsec < 2] == 'ON_STAR').mean():.1f}%"))  # fmt: skip
    empty = read(catalogue, "calibration/localization-empty").pixel_snr_at_star
    say(
        "4.5",
        "S/N at the source without a signal: standard deviation, above 4",
        (round(float(empty.std()), 2), f"{100 * (empty > 4).mean():.2f}%"),
    )
    inverted = read(catalogue, "calibration/localization-inverted")
    on = inverted[inverted.localization == "ON_STAR"]
    say(
        "4.5",
        "inverted signals attributed; of them below 10 d",
        (share(len(on), len(inverted), 0), int((on.period < 10).sum())),
    )
    say(
        "4.5",
        "survey signals attributed",
        f"{100 * (passed.localization == 'ON_STAR').mean():.1f}%",
    )
    above = bois[bois.period >= 10]
    say(
        "4.5",
        "BOIs above 10 d, of them MES above 8",
        (len(above), int((above.mes > 8).sum())),
    )
    say(
        "4.5",
        "BOIs with a KOI's, EB's or TCE's ephemeris",
        int(bois.kepler_signals.notna().sum()),
    )


if __name__ == "__main__":
    command, rest = sys.argv[1], sys.argv[2:]
    from calibration.paper_inputs import manifest

    {"manifest": manifest, "inputs": inputs, "numbers": numbers, "figures": figures}[
        command
    ](*rest)
