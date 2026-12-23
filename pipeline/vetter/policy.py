"""Vetting policies: named rules that may dismiss a candidate from its metrics."""

import math
import numbers

# Excess scatter per unit signal is clipped to [FLOOR, CEILING] before its log.
FLOOR, CEILING = 0.01, 10.0

FEATURES = (
    "log_depth_scatter", "log_channel_scatter", "secondary_to_primary_mes",
    "negative_to_primary_mes", "log_model_misfit", "log_period", "log_noise_mad",
    "log_max_mes", "cross_lane_ratio",
)  # fmt: skip

# PSF Flat's score, sealed on 6 December 2026.
POLICIES = {
    "linear-score": {
        "intercept": 2.0026,
        "weights": {
            "log_depth_scatter": -0.5990,
            "log_channel_scatter": -0.5070,
            "secondary_to_primary_mes": -4.4821,
            "negative_to_primary_mes": -0.9225,
            "log_model_misfit": -0.4311,
            "log_period": -1.2773,
            "log_noise_mad": -5.7609,
            "log_max_mes": 0.0000,
        },  # fmt: skip
        "nonnegative": ("log_max_mes",),
        "cut": -2.1603,
    },
}

# Odd/even at 5 sigma alone, or two pieces, never a secondary alone.
BINARY_GATE = {
    "secondary_significance": 5.0,  # over the fold's noise (MAD of the MES)
    "secondary_uniqueness": 2.0,  # over the next dip and the brightest bump, in noise
    "secondary_event_sigma": 3.0,  # its depth event by event, over their scatter
    "secondary_halves_sigma": 2.0,  # the same in either half of the baseline
    "occultation_albedo": 1.0,
    "odd_even_sigma": 5.0,
    "odd_even_corroborating_sigma": 3.0,
    "odd_even_transits": 3,  # each of odd and even
    "ellipsoidal_sigma": 7.0,
    "ellipsoidal_mass_ratio": 0.05,  # 50 Jupiter masses for a solar host
    "deep_primary_ppt": 30.0,
    "grazing_depth_ppt": 10.0,
    "grazing_impact": 0.8,
}
POLICIES["linear-score-binary-gate"] = POLICIES["linear-score"] | {
    "binary_gate": BINARY_GATE
}
# Transit by transit (vetter/single_transits.py): a second linear score per lane, on what is left of the signal without
# its transits on glitch days. Its weights go from `few` transits to `many` with log10 of their number, between RAMP;
# fitted on the development half (calibration/transit_gate.py).
TRANSIT_RAMP = (5.0, 30.0)
TRANSIT_FEATURES = (
    "glitch_excess", "log_mes", "share_left", "log_transits", "rest_ratio", "brightening", "chases", "log_noise_mad",
)  # fmt: skip
TRANSIT_SCORES = {
    "psf_flat": {
        "few": {
            "intercept": -13.3484,
            "glitch_excess": -0.7486,
            "log_mes": 2.5915,
            "share_left": 0.0000,
            "log_transits": 5.3638,
            "rest_ratio": 7.0047,
            "brightening": -14.2453,
            "chases": 4.2182,
            "log_noise_mad": -5.7325,
        },
        "many": {
            "intercept": -10.9451,
            "glitch_excess": -0.4950,
            "log_mes": 0.0000,
            "share_left": 4.3320,
            "log_transits": 2.5567,
            "rest_ratio": 6.9854,
            "brightening": -8.5198,
            "chases": 0.0000,
            "log_noise_mad": -7.3098,
        },
        "cut": -0.7302,
    },
    "sap_flat": {
        "few": {
            "intercept": -8.4156,
            "glitch_excess": -1.5972,
            "log_mes": 0.0000,
            "share_left": 0.0000,
            "log_transits": 6.5814,
            "rest_ratio": 2.9839,
            "brightening": -17.5244,
            "chases": 4.7579,
            "log_noise_mad": -9.4267,
        },
        "many": {
            "intercept": -15.0394,
            "glitch_excess": -0.4774,
            "log_mes": 0.3069,
            "share_left": 1.8060,
            "log_transits": 2.5272,
            "rest_ratio": 13.0837,
            "brightening": -7.3059,
            "chases": 0.0000,
            "log_noise_mad": -7.5498,
        },
        "cut": -1.1362,
    },
}
# A binary's eclipses are deep and V-shaped: a linear score of the fitted radius ratio r and impact parameter b, the
# shape counting more in strong signals (strength: log10 of the search's MES over 7). Above the cut it is dismissed.
# Fitted on the development half's planets and binaries that pass the transit gate (calibration/transit_gate.py).
SHAPE_SCORE = {
    "intercept": -3.2061,
    "radius_ratio": 8.1227,
    "radius_ratio_above_0.12": -3.2442,
    "impact": -1.4683,
    "v_above_0.9": -0.3311,
    "impact_x_strength": 2.5719,
    "radius_ratio_x_strength": 2.6156,
    "cut": -0.1513,
}
# Every gate: one secondary eclipse too deep for a planet is now enough, then the transits, then the shape.
POLICIES["linear-score-binary-transit-shape-gates"] = POLICIES[
    "linear-score-binary-gate"
] | {
    "binary_gate": BINARY_GATE | {"secondary_alone": True},
    "transit_gate": TRANSIT_SCORES,
    "shape_gate": SHAPE_SCORE,
}
# Each lane's own score where it is not PSF Flat's;
# every score refitted and sealed on the native development pass.
LANE_SCORES = {
    "sap_flat": {
        "intercept": 2.2684,
        "weights": {
            "log_depth_scatter": -0.6261,
            "log_channel_scatter": -0.6846,
            "secondary_to_primary_mes": -4.4423,
            "negative_to_primary_mes": -1.5441,
            "log_model_misfit": 0.1455,
            "log_period": -1.2342,
            "log_noise_mad": -5.1976,
            "log_max_mes": 0.0000,
        },
        "cut": -2.6568,
    },
    "sap_flat_with_psf_flat": {
        "intercept": 3.5076,
        "weights": {
            "log_depth_scatter": -0.4504,
            "log_channel_scatter": -0.4691,
            "secondary_to_primary_mes": -3.6148,
            "negative_to_primary_mes": -1.3446,
            "log_model_misfit": -0.1230,
            "log_period": -1.5312,
            "log_noise_mad": -5.4148,
            "log_max_mes": 0.0000,
            "cross_lane_ratio": 3.3188,
        },
        "cut": -2.7703,
    },
}  # fmt: skip
WITH_OTHER_LANE = {"sap_flat": "sap_flat_with_psf_flat"}

REASONS = {
    "score": "The vetting score is below its cut",
    "secondary": "A unique secondary eclipse deeper than a planet's occultation",
    "odd_even": "Odd and even transits differ in depth",
    "ellipsoidal": "Ellipsoidal variation of a stellar companion",
    "deep_primary": "A primary eclipse deeper or more grazing than a planet's usually is",
    "transits": "Fewer than two transits outside the glitch days",
    "transit_score": "Its transits look like glitches or noise",
    "shape_score": "An eclipse too deep and V-shaped for a planet",
}


def features(metrics):
    """Every policy feature from a signal's metrics; None where unavailable."""
    m = {k: v if _finite(v) else None for k, v in metrics.items()}
    primary = m.get("max_mes") if (m.get("max_mes") or 0) > 0 else None
    period = m.get("period") if (m.get("period") or 0) > 0 else None
    cadences = m.get("temporal_chi2_cadences")
    sec, neg, noise = m.get("max_sec_mes"), m.get("min_sec_mes"), m.get("mad_sec_mes")
    misfit = m.get("global_tran_red_chi2")
    return {
        "log_depth_scatter": _scatter(
            m.get("temporal_chi2_stat"), m.get("temporal_red_chi2"),
            cadences - 1 if cadences else None,
        ),
        "log_channel_scatter": _scatter(
            m.get("channel_chi2_stat"), m.get("channel_red_chi2"), cadences
        ),
        "secondary_to_primary_mes": sec / primary if primary and sec is not None else None,
        "negative_to_primary_mes": -neg / primary if primary and neg is not None else None,
        "log_model_misfit": _clipped_log(math.sqrt(max(misfit - 1.0, 0.0)) / primary)
        if primary and misfit is not None else None,
        "log_period": math.log10(period) if period else None,
        "log_noise_mad": math.log10(noise) if noise and noise > 0 else None,
        "log_max_mes": math.log10(max(primary, 1.0)) if primary else None,
        "cross_lane_ratio": _cross_lane_ratio(m, primary),
    }  # fmt: skip


def _cross_lane_ratio(m, primary):
    """The other lane's MES at the candidate's ephemeris."""
    cross, seen = m.get("cross_lane_mes"), m.get("cross_lane_events")
    if cross is None or not seen or not primary:
        return None
    expected = primary * math.sqrt(seen / max(m.get("num_transits") or 1, 1))
    return math.log10(min(max(cross / expected, 0.05), 3.0))


def score(values, policy):
    """A linear policy's score, or None when a feature is unavailable."""
    total = policy["intercept"]
    for name, weight in policy["weights"].items():
        if values[name] is None:
            return None
        total += weight * values[name]
    return total


def lane_policy(name, lane):
    """The policy `name` with `lane`'s own score."""
    return POLICIES[name] | LANE_SCORES.get(lane, {})


def has_score(lane):
    """Whether `lane` has its own fitted score (PSF Flat's is the policies')."""
    return lane == "psf_flat" or lane in LANE_SCORES


def score_lane(lane, values):
    """The lane whose score judges these feature values."""
    other = WITH_OTHER_LANE.get(lane)
    if other in LANE_SCORES and values.get("cross_lane_ratio") is not None:
        return other
    return lane


def assess(metrics, name, lane="psf_flat"):
    """{"state": "KEPT" or "DISMISSED", "failed": [what fired]}."""
    values = features(metrics)
    policy = lane_policy(name, score_lane(lane, values))
    value = score(values, policy)
    failed, evidence = [], []
    if value is not None and value < policy["cut"]:
        failed = [{"feature": "score", "value": value, "cut": f"< {policy['cut']}",
                   "reason": REASONS["score"]}]  # fmt: skip
    if policy.get("binary_gate"):
        pieces, dismissed = binary_pieces(metrics, policy["binary_gate"])
        if dismissed:
            failed += pieces
        else:
            evidence = pieces
    if policy.get("transit_gate"):
        failed += transit_pieces(metrics, policy["transit_gate"], lane)
    if policy.get("shape_gate"):
        failed += shape_pieces(metrics, policy["shape_gate"])
    verdict = {
        "policy": name,
        "state": "DISMISSED" if failed else "KEPT",
        "failed": failed,
    }
    if evidence and not failed:
        verdict["binary_evidence"] = evidence
    return verdict


def transit_features(metrics):
    """The transit score's features from a signal's metrics; None where its transits were not measured."""
    m = {k: v if _finite(v) else None for k, v in metrics.items()}
    if m.get("transits_mes") is None or m.get("mad_sec_mes") is None:
        return None
    rest = m.get("transits_rest_ratio")
    return {
        "glitch_excess": m["transits_glitch_excess"],
        "log_mes": math.log10(min(max(m["transits_mes"], 1.0), 50.0)),
        "share_left": min(max(m["transits_share_left"], 0.0), 1.2),
        "log_transits": math.log10(min(max(m["transits_good"], 0.5), 60.0)),
        "rest_ratio": min(max(rest if rest is not None else -0.5, -0.5), 1.3),
        "brightening": m["transits_brightening"],
        "chases": m["transits_chases"],
        "log_noise_mad": math.log10(min(max(m["mad_sec_mes"], 0.3), 5.0)),
    }


def transit_ramp(transits):
    """0 at few transits, 1 at many."""
    low, high = (math.log10(x) for x in TRANSIT_RAMP)
    return min(max((math.log10(max(transits, 1)) - low) / (high - low), 0.0), 1.0)


def transit_score(features, transits, score):
    w = transit_ramp(transits)
    few = score["few"]["intercept"]
    many = score["many"]["intercept"]
    for name in TRANSIT_FEATURES:
        few += score["few"][name] * features[name]
        many += score["many"][name] * features[name]
    return (1.0 - w) * few + w * many


def transit_pieces(metrics, scores, lane):
    """What the transit gate fires on; nothing where the transits were not measured."""
    count = metrics.get("transits_good")
    if not _finite(count) or lane not in scores:
        return []
    if count < 2:
        return [{"feature": "transits_good", "value": count, "cut": "< 2", "reason": REASONS["transits"]}]  # fmt: skip
    features = transit_features(metrics)
    if features is None:
        return []
    value, cut = (
        transit_score(features, metrics["transits"], scores[lane]),
        scores[lane]["cut"],
    )
    if value >= cut:
        return []
    return [{"feature": "transit_score", "value": value, "cut": f"< {cut}", "reason": REASONS["transit_score"]}]  # fmt: skip


def shape_features(metrics):
    """The shape score's features; None where the fit or the search's MES is unavailable."""
    depth, b, mes = (metrics.get(k) for k in ("depth_ppt", "b", "transits_search_mes"))
    if not (_finite(depth) and _finite(b) and _finite(mes)):
        return None
    ratio = math.sqrt(max(depth, 0.0) / 1000.0)
    strength = math.log10(min(max(mes, 7.0), 100.0) / 7.0)
    return {
        "radius_ratio": min(ratio, 0.6),
        "radius_ratio_above_0.12": max(ratio - 0.12, 0.0),
        "impact": b,
        "v_above_0.9": max(ratio + b - 0.9, 0.0),
        "impact_x_strength": b * strength,
        "radius_ratio_x_strength": min(ratio, 0.6) * strength,
    }


def shape_pieces(metrics, score):
    """What the shape gate fires on."""
    features = shape_features(metrics)
    if features is None:
        return []
    value = score["intercept"] + sum(score[k] * v for k, v in features.items())
    if value <= score["cut"]:
        return []
    return [{"feature": "shape_score", "value": value, "cut": f"> {score['cut']}", "reason": REASONS["shape_score"]}]  # fmt: skip


def gaussian_sigma(t, dof):
    """The Gaussian significance with the chance of Student's t at `dof` degrees of freedom."""
    from scipy import stats

    return float(stats.norm.isf(stats.t.sf(abs(t), dof)))


def binary_pieces(metrics, gate):
    """The pieces of binary evidence a signal's metrics show, and whether they dismiss it."""
    m = {
        k: v if _finite(v) or isinstance(v, bool) else None for k, v in metrics.items()
    }
    odd_even, decisive = _odd_even_piece(m, gate)
    secondary, ellipsoidal = _secondary_piece(m, gate), _ellipsoidal_piece(m, gate)
    primary = _primary_piece(m, gate)
    pieces = [
        piece
        for piece in (secondary, odd_even, ellipsoidal, primary)
        if piece is not None
    ]
    measured = [piece for piece in (secondary, odd_even, ellipsoidal) if piece]
    corroborated = len(measured) >= 2 or bool(primary and (secondary or ellipsoidal))
    alone = bool(secondary and gate.get("secondary_alone"))
    return pieces, decisive or corroborated or alone


def _at_least(value, cut):
    return value is not None and value >= cut


def _secondary_piece(m, gate):
    sec, noise = m.get("binary_secondary_mes"), m.get("binary_secondary_noise")
    rivals = [m.get("binary_next_dip_mes"), m.get("binary_brightening_mes")]
    albedo = m.get("binary_occultation_albedo")
    if sec is None or noise is None or albedo is None or None in rivals:
        return None
    noise = max(noise, 1.0)
    if (
        sec / noise >= gate["secondary_significance"]
        and (sec - max(rivals)) / noise >= gate["secondary_uniqueness"]
        and not m.get("binary_secondary_is_half_period")
        and not m.get("binary_secondary_is_own_transit")
        and _at_least(
            m.get("binary_secondary_event_sigma"), gate["secondary_event_sigma"]
        )
        and _at_least(
            m.get("binary_secondary_halves_sigma"), gate["secondary_halves_sigma"]
        )
        and albedo > gate["occultation_albedo"]
    ):
        return {"feature": "binary_occultation_albedo", "value": albedo,
                "cut": f"> {gate['occultation_albedo']}", "reason": REASONS["secondary"]}  # fmt: skip
    return None


def _odd_even_piece(m, gate):
    sigma = m.get("binary_odd_even_sigma")
    transits = min(
        m.get("binary_odd_transits") or 0, m.get("binary_even_transits") or 0
    )
    if sigma is None or transits < gate["odd_even_transits"]:
        return None, False
    # Welch's t, judged at its fewest degrees of freedom.
    sigma = gaussian_sigma(sigma, transits - 1)
    decisive = sigma >= gate["odd_even_sigma"]
    cut = gate["odd_even_sigma" if decisive else "odd_even_corroborating_sigma"]
    if sigma < cut:
        return None, False
    return {"feature": "binary_odd_even_sigma", "value": sigma, "cut": f">= {cut}",
            "reason": REASONS["odd_even"]}, decisive  # fmt: skip


def _ellipsoidal_piece(m, gate):
    ratio = m.get("binary_ellipsoidal_mass_ratio")
    strength = m.get("binary_ellipsoidal_sigma")
    if (
        ratio is not None
        and strength is not None
        and m.get("binary_ellipsoidal_halves_agree")
        and strength >= gate["ellipsoidal_sigma"]
        and ratio > gate["ellipsoidal_mass_ratio"]
    ):
        return {"feature": "binary_ellipsoidal_mass_ratio", "value": ratio,
                "cut": f"> {gate['ellipsoidal_mass_ratio']}", "reason": REASONS["ellipsoidal"]}  # fmt: skip
    return None


def _primary_piece(m, gate):
    """A primary eclipse deep or grazing enough to corroborate other binary evidence."""
    depth, impact = m.get("depth_ppt"), m.get("b")
    if depth is None:
        return None
    grazing = impact is not None and impact >= gate["grazing_impact"]
    if depth >= gate["deep_primary_ppt"] or (
        grazing and depth >= gate["grazing_depth_ppt"]
    ):
        return {"feature": "depth_ppt", "value": depth,
                "cut": f">= {gate['deep_primary_ppt']}, or >= {gate['grazing_depth_ppt']} at b >= {gate['grazing_impact']}",
                "reason": REASONS["deep_primary"]}  # fmt: skip
    return None


def _scatter(stat, red_chi2, dof):
    """log10 of sqrt((red_chi2 - 1) dof) / Z, with Z = stat sqrt(red_chi2) the statistic's signal."""
    if stat is None or red_chi2 is None or not dof or red_chi2 <= 0 or dof < 1:
        return None
    z = stat * math.sqrt(red_chi2)
    if z <= 0:
        return _clipped_log(CEILING)
    return _clipped_log(math.sqrt(max(red_chi2 - 1.0, 0.0) * dof) / z)


def _clipped_log(value):
    return math.log10(min(value, CEILING) + FLOOR)


def _finite(value):
    """A real number (numpy's too) that is finite; never a boolean."""
    return (
        isinstance(value, numbers.Real)
        and not isinstance(value, bool)
        and math.isfinite(value)
    )
