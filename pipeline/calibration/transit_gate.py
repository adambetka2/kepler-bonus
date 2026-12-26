"""The gates after the score and the binary gate: glitch days, every transit as the search measured it, the transit and
shape scores, their test and their use.

transit_gate.py glitches             photometry/glitch-days.json: where the development half's untouched curves dip
                                     together, and where the survey's detections pile up
transit_gate.py measure PARTITION    every transit of the signals the score and the binary gate keep (C program)
transit_gate.py fit                  each lane's transit score, on the development half
transit_gate.py fit-shape            the shape score, on the development half's signals the transit gate passes
transit_gate.py report PARTITION     planets kept, efficiency and false alarms without and with the gates
transit_gate.py survey PART/PARTS    every transit of the survey's kept signals, from the local light curves
transit_gate.py apply                every survey signal's gate: survey-gates.parquet, survey-transits.parquet, kept-signals.csv
"""

import json
import shutil
import subprocess
import sys
import tempfile
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from calibration import vetting_policy as vp  # noqa: E402
from calibration.paths import read_cases  # noqa: E402
from calibration.scoring import SYNTHETIC_PLANETS, efficiency_after, policy_kept  # noqa: E402
from runner.outputs import RunOutputs  # noqa: E402
from vetter.policy import (  # noqa: E402
    POLICIES,
    SHAPE_SCORE,
    TRANSIT_FEATURES,
    TRANSIT_SCORES,
    assess,
    binary_pieces,
    shape_features,
    shape_pieces,
    transit_features,
    transit_pieces,
    transit_ramp,
)
from vetter.single_transits import GLITCH_DAYS, gate_metrics, on_glitches  # noqa: E402

STUDIES = ROOT / "results/calibration-studies"
OUT = STUDIES / "2026-12-22-transit-gate"
TRANSITS = OUT / "search-transits"
RUNS = {
    ("psf_flat", "development"): "2026-12-05-psf-flat-development-native",
    ("sap_flat", "development"): "2026-12-05-sap-flat-development-native",
    ("psf_flat", "holdout"): "2026-12-06-psf-flat-holdout-native",
    ("sap_flat", "holdout"): "2026-12-06-sap-flat-holdout-native",
}
SAMPLES = {
    "psf_flat": ROOT / "data/calibration-sample",
    "sap_flat": ROOT / "data/calibration-sample-sap",
}
SURVEY = ROOT / "runtime/full-study"
CATALOGUE = ROOT / "catalogues/2026-12-full-study"
SURVEY_PROGRAM = ROOT / "cuda/build/survey"
SEALED = "linear-score-binary-gate"
GATES = "linear-score-binary-transit-shape-gates"
EXPOSURE = 0.02043361111111111
# Mission bins of six long cadences (about 3 h), the first at BKJD 120, to the end of the mission.
START, BIN, BINS, END = 120.0, 6 * EXPOSURE, 12050, 1592.0
# A curve dips where its bin mean lies DIP sigma below its quarter's median; a bin is bad where more than BAD times
# the lane's usual share of curves dip.
DIP, BAD, MIN_CURVES = 3.0, 3.0, 100
# Detections of longer periods than half a quarter pile up on glitches; their usual number is a 30-day running median.
LONG_PERIOD, RUNNING, FLOOR = 45.0, 241, 3.0
LOSS = 0.01  # of the development half's planets, per lane
SHAPE_LOSS = 0.02  # of its injected planets, both lanes together
# Each feature may only count this way for a signal.
SIGNS = {"glitch_excess": -1, "log_mes": 1, "share_left": 1, "log_transits": 1, "rest_ratio": 1,
         "brightening": -1, "chases": 1, "log_noise_mad": -1}  # fmt: skip


def robust_sigma(x):
    return 1.4826 * np.median(np.abs(x - np.median(x)))


def bins_of(time):
    return np.floor((np.asarray(time) - START) / BIN).astype(np.int64)


def packet(folder):
    with np.load(ROOT / folder / "photometry.npz") as z:
        m = z["mask"]
        return z["time"][m], z["flux"][m], z["quarter"][m]


def cases_of(lane, partition):
    cases = read_cases(SAMPLES[lane])
    return cases[cases.partition == partition]


# ---------------------------------------------------------------- glitch days


def dipping_curves(lane):
    """Per bin: the development half's untouched curves with data there, and those that dip."""
    cases = cases_of(lane, "development")
    valid, low = np.zeros(BINS), np.zeros(BINS)
    for folder in cases.prepared[cases.kind == "control_original"]:
        t, f, q = packet(folder)
        b = bins_of(t)
        for quarter in np.unique(q):
            m = q == quarter
            first = b[m].min()
            n = np.bincount(b[m] - first)
            mean = np.bincount(b[m] - first, f[m]) / np.maximum(n, 1)
            full = n >= 3
            if full.sum() < 50:
                continue
            sigma = robust_sigma(mean[full])
            if not sigma > 0:
                continue
            at = first + np.flatnonzero(full)
            valid[at] += 1
            low[at] += mean[full] < np.median(mean[full]) - DIP * sigma
    return valid, low


def survey_rows(folder, wanted=None):
    """The survey's rows (chunks: signals only; full: every stage), those of `wanted` cases."""
    for chunk in sorted((SURVEY / folder).glob("*.jsonl.zst")):
        run = subprocess.run(["zstd", "-dcq", chunk], capture_output=True, check=True, stdin=subprocess.DEVNULL)  # fmt: skip
        for line in run.stdout.splitlines():
            at = line.find(b'"case_id":"') + 11
            if wanted is None or line[at : line.find(b'"', at)].decode() in wanted:
                yield json.loads(line)


def detections_per_bin():
    """Per lane, the transits of the survey's long-period detections in each bin, without the sample's own stars."""
    stars = set()
    for folder in SAMPLES.values():
        stars |= set(pd.read_parquet(folder / "cases.parquet", columns=["source_id"]).source_id.astype(str))  # fmt: skip
    counts = {lane: np.zeros(BINS) for lane in SAMPLES}
    for row in survey_rows("chunks"):
        lane, star = row["case_id"].split(":")
        if star in stars:
            continue
        for s in row.get("signals") or []:
            if s["period"] > LONG_PERIOD:
                b = bins_of(np.arange(s["t0"], END, s["period"]))
                np.add.at(counts[lane], b[(b >= 0) & (b < BINS)], 1.0)
    return counts


def glitches():
    from scipy.ndimage import median_filter

    counts = detections_per_bin()
    bad, excess, note = {}, {}, {}
    for lane in SAMPLES:
        valid, low = dipping_curves(lane)
        known = valid >= MIN_CURVES
        share = np.where(known, (low + 0.5) / np.maximum(valid, 1), 0.0)
        usual = float(np.median(share[known]))
        at = np.flatnonzero(share > BAD * usual)
        runs = np.split(at, np.flatnonzero(np.diff(at) > 1) + 1)
        bad[lane] = [[int(r[0]), int(r[-1])] for r in runs]
        running = median_filter(counts[lane], size=RUNNING, mode="nearest")
        level = np.log((counts[lane] + FLOOR) / (running + FLOOR))
        excess[lane] = [round(float(x), 3) for x in np.maximum(level, 0.0)]
        note[lane] = {"usual_share": round(usual, 5), "bad_days": round(len(at) * BIN, 1), "windows": len(runs)}  # fmt: skip
    record = {
        "description": f"Mission bins of six cadences; bin i starts at first_bkjd + i bin_days. bad: inclusive ranges in "
        f"which more than {BAD:g} times the usual share of the development half's untouched light curves lie {DIP:g} "
        f"sigma below their quarter's median. excess: ln of the survey's detections (periods above {LONG_PERIOD:g} d) "
        "with a transit in the bin over their 30-day running median, at least 0.",
        "source": "calibration/transit_gate.py glitches",
        "first_bkjd": START, "bin_days": BIN, "count": BINS, "lanes": note, "bad": bad, "excess": excess,
    }  # fmt: skip
    GLITCH_DAYS.write_text(json.dumps(record) + "\n")
    shutil.copy(GLITCH_DAYS, ROOT / "cuda/data" / GLITCH_DAYS.name)
    print(note)


# ------------------------------------------------------------------- transits


def request(signals, searched):
    """The C program's "transits" rows: each signal's clock and those the search had masked before it."""
    place = {r.get("signal_id"): i for i, r in enumerate(searched)}
    return [
        {"signal_id": s["signal_id"], "period": s["period"], "t0": s["t0"], "tdur": s["tdur"],
         "earlier": [[x["period"], x["t0"], x["tdur"]] for x in searched[: place[s["signal_id"]]]]}
        for s in signals
    ]  # fmt: skip


def run_survey(manifest, out, workers=2):
    log = Path(out).with_suffix(".log.json")
    subprocess.run([SURVEY_PROGRAM, "--data", ROOT / "cuda/data", "--workers", str(workers), manifest, out, log],
                   check=True, capture_output=True)  # fmt: skip


def kept_signals(lane, partition, *, historical_fit=False):
    # Reproduce the original fitting roster only when fitting the frozen scores.
    # It included candidates with metric failures. Reports always use full verdicts.
    if historical_fit and partition != "development":
        raise ValueError("Only development candidates enter the historical fit")
    cases = cases_of(lane, partition)
    c = pd.read_parquet(STUDIES / RUNS[lane, partition] / "score/candidates.parquet")
    c = c[c.case_id.isin(cases.case_id)].reset_index(drop=True)
    assessed = c.drop(columns="metric_errors") if historical_fit else c
    c = c[policy_kept(assessed, (SEALED,))[SEALED]]
    c = c.drop(columns=["kind", "source_id", "family", "partition"], errors="ignore")
    return c.merge(
        cases[["case_id", "kind", "source_id", "family", "prepared"]], on="case_id"
    )


def measure(partition):
    TRANSITS.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", suffix=".jsonl") as manifest:
        for lane in SAMPLES:
            stored = RunOutputs(STUDIES / RUNS[lane, partition] / "attempts/1")
            signals = kept_signals(
                lane, partition, historical_fit=partition == "development"
            )
            for case, group in signals.groupby("case_id", sort=False):
                found = stored.read_json(case, "detections/detections.json")
                clocks = {c["signal_id"]: c for c in found["candidates"]}
                rows = request([clocks[s] for s in group.signal_id], found.get("search_detections") or found["candidates"])  # fmt: skip
                manifest.write(json.dumps({"case_id": f"{lane}:{case}", "view": lane, "transits": rows,
                                           "prepared": str(ROOT / group.prepared.iloc[0])}) + "\n")  # fmt: skip
        manifest.flush()
        run_survey(manifest.name, TRANSITS / f"{partition}.jsonl")


def original_dates(time, flux, quarter, original):
    """Each scrambled cadence's own date before its block was moved."""
    dates = time.copy()
    for k in np.unique(quarter):
        at = np.flatnonzero(quarter == k)
        dates[at[np.argsort(flux[at], kind="stable")]] = time[
            at[np.argsort(original[1][at], kind="stable")]
        ]
    return dates


def measured(path):
    """{(case, signal): transits} of the C program's output."""
    out = {}
    for line in open(path):
        row = json.loads(line)
        for s in (row.get("stages") or {}).get("transits") or []:
            out[row["case_id"], s["signal_id"]] = {
                k: np.array(s[k], float)
                for k in ("centre", "num", "den", "coverage", "chases")
            }
    return out


def signals_with_metrics(lane, partition, *, historical_fit=False):
    """The kept signals with the gate's metrics; a scrambled curve's transits keep their own dates."""
    signals = kept_signals(lane, partition, historical_fit=historical_fit)
    clock = RunOutputs(STUDIES / RUNS[lane, partition] / "attempts/1").database
    clock = pd.read_sql(
        "SELECT case_id, signal_id, tdur AS duration FROM candidates", clock
    )
    signals = signals.merge(clock, on=["case_id", "signal_id"], validate="1:1")
    cases = cases_of(lane, partition)
    host = cases[cases.kind == "control_original"].set_index("source_id").prepared
    transits, rows, moved = (
        measured(TRANSITS / f"{partition}.jsonl"),
        [],
        (None, None, None),
    )
    for s in signals.itertuples():
        x = transits[f"{lane}:{s.case_id}", s.signal_id]
        centres = x["centre"]
        if s.kind == "control_scrambled":
            if moved[0] != s.case_id:
                t, f, q = packet(s.prepared)
                moved = s.case_id, t, original_dates(t, f, q, packet(host[s.source_id]))
            near = np.clip(
                np.searchsorted(moved[1], centres - EXPOSURE / 2), 0, len(moved[1]) - 1
            )
            centres = moved[2][near]
        rows.append(gate_metrics(x, *on_glitches(centres, s.duration, lane)))
    return signals.join(pd.DataFrame(rows, index=signals.index))


def metrics_of(frame):
    """Each row's vetting metrics (the m_ columns), its transits' and the search's MES."""
    names = {c: c.removeprefix("m_") for c in frame if c.startswith(("m_", "transits"))}
    rows = frame[list(names)].rename(columns=names).to_dict("records")
    return [m | {"transits_search_mes": s} for m, s in zip(rows, frame.mes)]


# ----------------------------------------------------------------- the score


def design(metrics):
    """Each feature for few and for many transits, and the ramp between them."""
    rows = []
    for m in metrics:
        features = transit_features(m)
        w = transit_ramp(m["transits"])
        x = (
            [features[k] for k in TRANSIT_FEATURES]
            if features
            else [np.nan] * len(TRANSIT_FEATURES)
        )
        rows.append([(1 - w) * v for v in x] + [w * v for v in x] + [w])
    return np.array(rows, float)


def is_planet(signals):
    return (
        signals.match.eq("exact") & signals.label.isin(["planet", "known_planet"])
    ).to_numpy()


def training_signals():
    """The original development roster, including unresolved measurements."""
    return {
        lane: signals_with_metrics(lane, "development", historical_fit=True)
        for lane in SAMPLES
    }


def transit_scores(training):
    """Each lane's penalised logistic score of its planets against its unidentified signals."""
    scores = {}
    for lane, s in training.items():
        planet = is_planet(s)
        used = (
            planet
            | (
                s.label.eq("unexplained") & ~s.kind.str.contains("inverted|scrambled")
            ).to_numpy()
        )
        x = design(metrics_of(s))
        used &= np.isfinite(x).all(axis=1)
        center, scale = x[used].mean(axis=0), x[used].std(axis=0)
        sign = np.array([SIGNS[k] for k in TRANSIT_FEATURES] * 2 + [1.0])
        signed = tuple(range(2 * len(TRANSIT_FEATURES)))
        intercept, weights = vp.logistic(
            sign * (x[used] - center) / scale, planet[used].astype(float), signed
        )
        weights = sign * weights / scale
        intercept = intercept - weights @ center
        n = len(TRANSIT_FEATURES)
        few = {"intercept": intercept} | dict(zip(TRANSIT_FEATURES, weights[:n]))
        many = {"intercept": intercept + weights[2 * n]} | dict(
            zip(TRANSIT_FEATURES, weights[n : 2 * n])
        )
        few, many = (
            {k: round(float(v), 4) for k, v in side.items()} for side in (few, many)
        )
        rounded = np.array([few[k] for k in TRANSIT_FEATURES] + [many[k] for k in TRANSIT_FEATURES]
                           + [many["intercept"] - few["intercept"]])  # fmt: skip
        value = few["intercept"] + x[planet & used] @ rounded
        scores[lane] = {
            "few": few,
            "many": many,
            "cut": round(float(np.quantile(value, LOSS)), 4),
        }
        print(
            lane,
            int(planet[used].sum()),
            "planets,",
            int((used & ~planet).sum()),
            "unidentified",
        )
    return scores


def fit():
    scores = transit_scores(training_signals())
    (OUT / "scores.json").write_text(json.dumps(scores, indent=1) + "\n")
    print(json.dumps(scores, indent=1))


def fired(metrics, lane):
    """The first gate that dismisses a signal the sealed vetting kept; None when every gate passes it."""
    policy = POLICIES[GATES]
    if transit_pieces(metrics, policy["transit_gate"], lane):
        return "transits"
    if binary_pieces(metrics, policy["binary_gate"])[1]:
        return "secondary"
    return "shape" if shape_pieces(metrics, policy["shape_gate"]) else None


def shape_score(training):
    """The shape score: binaries against planets of both lanes, among the signals the transit gate passes."""
    x, binary, injected = [], [], []
    for lane, s in training.items():
        eclipsing = s.label.str.contains("eclipsing").to_numpy()
        s = s[is_planet(s) | eclipsing]
        for m, label in zip(metrics_of(s), s.label):
            if not transit_pieces(m, TRANSIT_SCORES, lane):
                x.append(list(shape_features(m).values()))
                binary.append("eclipsing" in label)
                injected.append(label == "planet")
    x, binary, injected = np.array(x, float), np.array(binary), np.array(injected)
    center, scale = x.mean(axis=0), x.std(axis=0) + 1e-9
    intercept, weights = vp.logistic((x - center) / scale, binary.astype(float))
    weights = weights / scale
    intercept = intercept - weights @ center
    cut = np.quantile(intercept + x[injected] @ weights, 1 - SHAPE_LOSS)
    names = [k for k in SHAPE_SCORE if k not in ("intercept", "cut")]
    score = {"intercept": intercept} | dict(zip(names, weights)) | {"cut": cut}
    score = {k: round(float(v), 4) for k, v in score.items()}
    print(int(binary.sum()), "binaries,", int((~binary).sum()), "planets")
    return score


def fit_shape():
    score = shape_score(training_signals())
    print(json.dumps(score, indent=1))
    print("as in vetter.policy:", score == SHAPE_SCORE)


def unshuffled(cases):
    """Scrambled curves whose usable flux is identical to the original."""
    host = cases[cases.kind == "control_original"].set_index("source_id").prepared
    return {
        r.case_id for r in cases[cases.kind == "control_scrambled"].itertuples()
        if np.array_equal(packet(r.prepared)[1], packet(host[r.source_id])[1])
    }  # fmt: skip


def truth_of(lane, partition, cases):
    """The searchable planets, known planets keyed alike in both lanes."""
    extra = [
        k for k in ("family", "population", "g_mag", "psf_flat_twin") if k in cases
    ]
    truth = pd.read_parquet(STUDIES / RUNS[lane, partition] / "score/signals.parquet")
    truth = truth.drop(columns=[*extra, "partition"], errors="ignore")
    truth = truth.merge(cases[["case_id", *extra]], on="case_id")
    truth = truth[truth.inside_range & truth.enough_transits]
    star = truth.get("psf_flat_twin", pd.Series(None, truth.index, object))
    return truth.assign(
        planet=list(zip(star.where(star.notna(), truth.case_id), truth.signal))
    )


def false_alarms(signals, cases, skip):
    out = {}
    false = signals[signals.label == "unexplained"]
    for kind in (
        "control_original",
        "control_scrambled",
        "control_inverted",
        "artifacts",
    ):
        member = (
            cases.kind.str.contains("artifact")
            if kind == "artifacts"
            else cases.kind == kind
        )
        curves = set(cases.case_id[member]) - skip
        f = false[false.case_id.isin(curves)]
        long = f.period >= 10
        out[kind] = {"curves": len(curves), "with_signal": int(f.case_id.nunique()),
                     "above_10_d": int(f.case_id[long].nunique()), "below_10_d": int(f.case_id[~long].nunique())}  # fmt: skip
    return out


def report(partition):
    """What the vetting keeps without and with the gates."""
    record, known, found = {}, {False: set(), True: set()}, set()
    for lane in SAMPLES:
        cases = cases_of(lane, partition)
        truth, skip = truth_of(lane, partition, cases), unshuffled(cases)
        measured = signals_with_metrics(lane, partition)
        # Exclude unchanged scrambles from signal totals as well as control rates.
        s = measured[~measured.case_id.isin(skip)].copy()
        s["failed"] = [fired(m, lane) for m in metrics_of(s)]
        s["passed"] = s.failed.isna()
        s.to_parquet(OUT / f"signals-{lane}-{partition}-gates.parquet")
        real = truth[(truth.signal_kind == "known_planet") & (truth.outcome == "exact")]
        injected = truth[
            (truth.signal_kind == "planet") & truth.kind.isin(SYNTHETIC_PLANETS)
        ]
        c = pd.read_parquet(
            STUDIES / RUNS[lane, partition] / "score/candidates.parquet"
        )
        c = c[c.case_id.isin(cases.case_id)].reset_index(drop=True)
        # Count searchable truth signals, excluding the separate artifact copies.
        recovered = injected[injected.outcome == "exact"]
        injected_keys = list(zip(recovered.case_id, recovered.matched_signal_id))
        found |= set(real.planet)
        record[lane] = {}
        for gated in (False, True):
            kept = s[s.passed] if gated else s
            keys = set(zip(kept.case_id, kept.signal_id))
            retained = {
                p
                for p, k in zip(real.planet, zip(real.case_id, real.matched_signal_id))
                if k in keys
            }
            known[gated] |= retained
            flags = np.array([k in keys for k in zip(c.case_id, c.signal_id)])
            curve = efficiency_after(injected, c, flags, 100)["gamma_fit"]
            record[lane]["with_gates" if gated else "without_gates"] = {
                "signals": len(kept), "snr_50": round(curve["snr_at_50pct"], 2), "snr_90": round(curve["snr_at_90pct"], 2),
                "injected_planets": sum(k in keys for k in injected_keys),
                "known_planets": len(retained),
                "eclipsing_binaries": int(kept.label.str.contains("eclipsing").sum()),
                "false_alarms": false_alarms(kept, cases, skip),
            }  # fmt: skip
    record["known_planets_kept_in_either_lane"] = {
        "found": len(found), "without_gates": len(known[False]), "with_gates": len(known[True]),
        "share": round(len(known[True]) / len(found), 4),
    }  # fmt: skip
    (OUT / f"report-{partition}-gates.json").write_text(
        json.dumps(record, indent=1) + "\n"
    )
    print(json.dumps(record, indent=1))


# ---------------------------------------------------------------- the survey


def kept_rows():
    """Every signal of the survey that the score and the binary gate keep."""
    return pd.read_csv(
        CATALOGUE / "kept-signals.csv", dtype={"source_id": str}, low_memory=False
    )


def survey_transits():
    """{(case, signal): transits} of every survey signal measured so far."""
    transits = {}
    for path in sorted(TRANSITS.glob("survey-*.jsonl")):
        transits |= measured(path)
    return transits


def survey_requests():
    """{case: (its request, usable cadences)} and {(case, signal): its metrics}, from the survey's rows."""
    kept = kept_rows()
    wanted = (
        kept.groupby(kept.lane + ":" + kept.source_id).signal_id.apply(set).to_dict()
    )
    cases, metrics = {}, {}
    for row in survey_rows("full", wanted):
        found, signals = row["stages"]["detect"], wanted[row["case_id"]]
        clocks = [c for c in found["candidates"] if c["signal_id"] in signals]
        cases[row["case_id"]] = (
            request(clocks, found.get("search_detections") or found["candidates"]),
            row["stages"]["prepare"]["usable_cadences"],
        )
        for b in row["stages"]["bois"]["results"]:
            if b["signal_id"] in signals:
                metrics[row["case_id"], b["signal_id"]] = b["vetting"]["metrics"]
    return cases, metrics


def survey(part, parts, batch=400):
    """The transits of every kept signal not yet measured, its light curve prepared as the survey's was."""
    from calibration.survey_curves import prepared_packet, shard_of

    warnings.filterwarnings("ignore")
    out = TRANSITS / f"survey-kept-{part}of{parts}.jsonl"
    done = set(survey_transits())
    kept = kept_rows()
    keys = zip(kept.lane + ":" + kept.source_id, kept.signal_id)
    missing = {case for case, signal in keys if (case, signal) not in done}
    cases, _ = survey_requests()
    todo = sorted((str(shard_of(case.split(":")[1])), case) for case in missing)
    todo = [t for t in todo if int(t[0][-4:]) % parts == part]
    stellar = {}
    with open(SURVEY / "manifest.jsonl") as stream:
        for line in stream:
            row = json.loads(line)
            stellar[row["case_id"]] = row.get("stellar")
    for at in range(0, len(todo), batch):
        with tempfile.TemporaryDirectory() as scratch:
            manifest = Path(scratch) / "manifest.jsonl"
            with open(manifest, "w") as stream:
                for shard, case in todo[at : at + batch]:
                    transits, usable = cases[case]
                    folder = prepared_packet(
                        Path(shard), case, stellar[case], usable, Path(scratch)
                    )
                    row = {
                        "case_id": case,
                        "view": case.split(":")[0],
                        "prepared": str(folder),
                        "transits": transits,
                    }
                    stream.write(json.dumps(row) + "\n")
            run_survey(manifest, Path(scratch) / "out.jsonl")
            with open(out, "a") as stream:
                stream.write((Path(scratch) / "out.jsonl").read_text())
        print(min(at + batch, len(todo)), "of", len(todo), flush=True)


def transit_table(rows, transits):
    """One row per transit: its centre, SES, coverage, Chases and whether it lies on a glitch."""
    parts = []
    for r in rows.itertuples():
        x = transits[f"{r.lane}:{r.source_id}", r.signal_id]
        parts.append(
            pd.DataFrame({
                "lane": r.lane, "signal_id": r.signal_id, "centre": x["centre"],
                "ses": x["num"] / np.sqrt(x["den"]), "coverage": x["coverage"], "chases": x["chases"],
                "glitch": on_glitches(x["centre"], r.tdur, r.lane)[0],
            })
        )  # fmt: skip
    return pd.concat(parts, ignore_index=True)


def apply():
    """The gate that dismisses each signal the first two tests keep; calibration/localization.py makes the BOI list."""
    rows, (_, metrics) = (
        kept_rows().drop(columns="failed_gate", errors="ignore"),
        survey_requests(),
    )
    transits = survey_transits()
    found, rules = [], []
    for r in rows.itertuples():
        key = f"{r.lane}:{r.source_id}", r.signal_id
        x = transits[key]
        own = gate_metrics(x, *on_glitches(x["centre"], r.tdur, r.lane))
        found.append(own)
        m = metrics[key] | own | {"transits_search_mes": r.mes}
        rules.append(
            (
                fired(m, r.lane),
                ";".join(f["feature"] for f in assess(m, GATES, r.lane)["failed"]),
            )
        )
    gates, features = zip(*rules)
    table = rows.join(pd.DataFrame(found, index=rows.index))
    table = table.assign(failed=gates, rules_fired=features)
    table.to_parquet(OUT / "survey-gates.parquet")
    transit_table(table, transits).to_parquet(OUT / "survey-transits.parquet")
    print(pd.crosstab(table.lane, table.failed.fillna("pass")).to_string())
    rows.assign(failed_gate=gates).to_csv(CATALOGUE / "kept-signals.csv", index=False)


if __name__ == "__main__":
    command, rest = sys.argv[1], sys.argv[2:]
    if command == "survey":
        part, parts = (int(x) for x in rest[0].split("/"))
        survey(part, parts)
    else:
        {
            "glitches": glitches,
            "measure": measure,
            "fit": fit,
            "fit-shape": fit_shape,
            "report": report,
            "apply": apply,
        }[command](*rest)
