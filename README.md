# Kepler Bonus survey

Between September and November 2026 I searched the Kepler Bonus (KBonus) background-source light curves for transiting planets in two campaigns, and statistically validated ten new exoplanets among their candidates. This repository holds both surveys, the validation records, and KeplerX, the pipeline of my third campaign.

Write-up: [Finding and validating 10 new exoplanets in the Kepler Bonus archival light curves](https://adambetka.com/kepler-bonus-survey/) (Adam Betka, November 2026).

## Summary

KBonus ([Martínez-Palomera et al. 2023](https://arxiv.org/abs/2310.17733)) provides PSF photometry of 406,547 Gaia DR3 background sources that fell on the pixels Kepler downloaded around its targets in 2009–2013, most of them at G = 16–18.

My first campaign (v1) searched all 406,547 sources. Its deterministic search produced 989 Bonus Objects of Interest (BOIs), and its shallow detector, which I calibrated less well, 2,438 more that I mark as BOI*. The second (v2) searched 57,889 M and K dwarfs in crowding-corrected SAP flux and produced 663 BOIs. A BOI should be counted as something a little below a DR25 planet candidate, while already being stronger than a TOI. A BOI* is weaker: the shallow detector let through many false positives, but two of the validated planets come from it.

I validated ten planets statistically with a Kepler adaptation of TRICERATOPS, six on their target star and four by multiplicity. Seven come from v1 and three from v2, and none matches a known planet, KOI, TCE or TOI.

The third campaign (v3) runs on KeplerX. I calibrate its detection and vetting on 23,127 injected, known-planet and false-positive cases that I built from real KBonus light curves, and I keep half of them as a sealed holdout.

## KeplerX

KeplerX is a modern toolset for discovering exoplanets.

It couldn't have been built without the existence of decades of institutional knowledge of astronomy, papers and toolings prepared by the amazing authors:

- [TRASHDUMP and RECYCLEBin](https://github.com/robertfwilson/trashdump) — Robert F. Wilson
- [INCInERATOr](https://github.com/juliemoqs/incinerator) — Julie Moquin, Robert F. Wilson, Jorge Martínez-Palomera and Christina Hedges
- [TRICERATOPS](https://github.com/stevengiacalone/triceratops) — Steven Giacalone
- [batman](https://github.com/lkreidberg/batman) — Laura Kreidberg
- [dynesty](https://github.com/joshspeagle/dynesty) — Joshua S. Speagle and Sergey E. Koposov
- [juliet](https://github.com/nespinoza/juliet) — Néstor Espinoza
- [PyTransit](https://github.com/hpparvi/PyTransit) — Hannu Parviainen
- [wotan](https://github.com/hippke/wotan) — Michael Hippke
- [lkprf](https://github.com/lightkurve/lkprf) — Christina Hedges and the TESS Science Support Center
- [lamatrix](https://github.com/christinahedges/lamatrix) — Christina Hedges
- [Lightkurve](https://github.com/lightkurve/lightkurve) — Geert Barentsen and the Lightkurve Collaboration
- [Kepler Bonus (KBonus) light curves](https://archive.stsci.edu/hlsp/kbonus-bkg) — Jorge Martínez-Palomera, Christina Hedges and Jessie Dotson
- [Mean dwarf stellar color and effective temperature sequence](https://www.pas.rochester.edu/~emamajek/EEM_dwarf_UBVIJHK_colors_Teff.txt) — Eric Mamajek (Pecaut & Mamajek 2013)
- [Astropy](https://www.astropy.org) and [astroquery](https://github.com/astropy/astroquery) — the Astropy and astroquery developers

## Data

KBonus extracts its light curves by linearized field deblending ([Hedges et al. 2021](https://arxiv.org/abs/2106.08411)) and publishes them as the MAST high-level science product [`kbonus-bkg`](https://archive.stsci.edu/hlsp/kbonus-bkg). I identify every source by its Gaia DR3 `source_id`.

Two kinds of photometry matter here. PSF Flat, KBonus's flattened PSF light curve, exists for 250,923 sources. The stitched SAP flux exists for all of them, and 155,624 sources have SAP only, with a median G of 17.9 and a median of 4 quarters.

I name candidates `BOI-<Gaia DR3 source_id>-<signal>`, following the KBonus team's nomenclature. A BOI* keeps the same identifier.

## Campaigns

| | v1 (complete, 10 Oct 2026) | v2 (complete, 18 Oct 2026) | v3 (prepared) |
| --- | --- | --- | --- |
| Sample | all 406,547 sources | 57,889 M/K dwarfs (27,454 M, 30,435 K) | all 406,547 sources, 513,828 light curves |
| Photometry | PSF Flat; PSF and SAP quarter-diagonal views | SAP − (1 − `CROWDSAP`) × quarter median | PSF Flat (250,923); SAP where PSF Flat is absent or covers < 90% of cadences (262,905) |
| Detector | event-seeded deterministic search in Rust (BLS-like periodic lane, single-event lane) plus a shallow BLS detector | shallow-BLS lineage with local-noise and coherence ranking | KeplerX Detector: TRASHDUMP's iterative matched-filter search, compiled |
| Periods | 0.2 d to min(1,000 d, baseline/2); calibrated core 0.5–100 d | 0.5–30 d, plus a 30–100 d long-period band | 0.5–500 d, ≥ 3 transits, MES ≥ 7.1 |
| Vetting | five ordered gates: shape, orbital, instrument, localization, contamination | the same gates | Vetter metrics, a scale-free vetting score, a binary gate and pixel-level localization (INCInERATOr) |
| Outcome | 99,505 proposals: 60,858 held, 35,200 dismissed, 3,447 promoted. Deterministic search: 989 BOIs on 892 sources, 147 of them main-transit on 116 sources. Shallow detector alone: 2,438 BOIs* on 2,146 sources | 56,786 searched, 17,940 proposals, 663 BOIs on 473 sources | not started |

Before launching v1 I froze its configuration and code and bound them by hash. [`results/kbonus-20261010/`](results/kbonus-20261010/) records the outcome of every proposal, with its stage and reason. My October 2026 report is a selection of 125 of them: 118 BOIs and 7 BOIs*.

In v2 I first searched the 51,650 hosts on which a 1,000 ppm transit can reach white-noise S/N 7.1, then the remaining 6,239 in a separate run. The [v2 SAP proposal catalogue](results/mk-sap-proposals-20261019.csv) lists every signal with its ephemeris and vetting outcome, including 13,232 held and 4,045 dismissed proposals.

Method and records: [`docs/survey-method.md`](docs/survey-method.md), [`docs/survey-results.md`](docs/survey-results.md), [`docs/mk-survey.md`](docs/mk-survey.md), [`docs/keplerX.md`](docs/keplerX.md).

## Statistical validation

I validate candidates with TRICERATOPS ([Giacalone et al. 2021](https://arxiv.org/abs/2002.00691)) at commit `d20875c`. The protocol I adopted, `TRICERATOPS_KEPLER_V3` ([`docs/triceratops-v3.md`](docs/triceratops-v3.md)), replaces its scenario likelihood with a joint quarter-response likelihood.

Kepler's quarterly roll changes each star's share of a KBonus aperture by a median factor of three, and up to 21, across BOI scenes. V3 therefore scores every cadence with its own quarter's flux shares, which it computes from the calibrated Kepler PRF at Gaia DR3 positions. It uses a quarter only if the modelled response reproduces the observed SAP flux within 20%, scales the noise quarter by quarter by the robust out-of-transit scatter and the red-noise factor, and integrates each model over the exposure of that case.

A planet passes when:

- its mean FPP is below 1.5% and its mean NFPP below 0.1% over 20 repeats, and a case stops early if both of its first two repeats give FPP ≥ 10% or NFPP ≥ 1%;
- its host has RUWE ≤ 1.4 and no Gaia source within 1.5″;
- its transit reaches S/N 15, its radius stays below 8 R⊕, and no secondary at phase 0.5 reaches S/N 3. Larger objects count as Possible Planets.

A signal in a system with several candidates may also pass with the multiplicity boost FPP′ = FPP / (FPP + b(1 − FPP)), b = 5.5, if it has S/N > 10, P > 1.6 d, R < 9 R⊕ and a Hill-stable system ([Lissauer et al. 2014](https://arxiv.org/abs/1402.6352); [Rowe et al. 2014](https://arxiv.org/abs/1402.6534)).

I validated the first three planets under the earlier protocol V1, with the same FPP, NFPP and RUWE limits. Stellar parameters come from Gaia DR3 FLAME or the TIC, and from an isoclassify fit where neither has them.

Protocol: [`docs/post-boi-protocol.md`](docs/post-boi-protocol.md). Records: [`docs/boi-validation.md`](docs/boi-validation.md), [`docs/mk-statistical-validation.md`](docs/mk-statistical-validation.md), [`results/boi-validation/`](results/boi-validation/).

## Validated planets

| Planet | Gaia DR3 source_id | P (d) | R (R⊕) | FPP | NFPP | Protocol | Validated | Found in |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| KIC 8745833 b | 2127186564572468352 | 4.566 | 4.97 | 0.455% | 2.7e-50% | V1 | on target | v1 |
| KIC 8878385 b | 2127169041106093184 | 5.905 | 3.45 | 0.276% | 5e-23% | V3 | on target | v1 |
| KIC 10528996 c | 2127936912539397632 | 8.556 | 2.05 | 0.574% | 7e-9% | V3 | on target | v1 (BOI*) |
| KIC 10528996 b | 2127936912539397632 | 13.745 | 2.84 | 0.659% | 9e-99% | V3 | on target | v1 (BOI*) |
| KIC 6699887 b | 2077554781499350144 | 15.114 | 2.66 | 0.696% | 0.036% | V1 | on target | v1 |
| KIC 4829494 b | 2101047904706267264 | 16.11 | 7.51 | 1.333% | 0.093% | V1 | on target | v1 |
| KIC 6699887, 47.69 d | 2077554781499350144 | 47.69 | 2.5 | 2.12% → 0.39% | 3e-11% | V3 | multiplicity | v1 |
| KIC 6267058, 11.79 d | 2104058096963805696 | 11.79 | 3.32 | 2.03% → 0.37% | ~1e-6% | V3 | multiplicity | v2 |
| KIC 6267058, 16.74 d | 2104058096963805696 | 16.74 | 2.82 | 2.32% → 0.43% | ~1e-6% | V3 | multiplicity | v2 |
| KIC 6267058, 29.31 d | 2104058096963805696 | 29.31 | 4.25 | 2.57% → 0.48% | ~1e-6% | V3 | multiplicity | v2 |

FPP and NFPP are means over the repeats, and an arrow gives the value before and after the multiplicity boost. Radii are medians of the transit fit or of the TRICERATOPS planet scenario. These are conditional statistical validations under the declared scenario models, not mass measurements.

## Calibration, completeness and reliability

I report completeness and reliability the way Kepler DR25 does ([Thompson et al. 2018](https://arxiv.org/abs/1710.06758); [Christiansen et al. 2020](https://arxiv.org/abs/2010.04796)).

### v1 and v2

Both campaigns passed development recovery checks, but I have not measured the population completeness or reliability of either, so their BOI counts are discoveries, not occurrence rates.

In development, v1 recovered 542 of 687 known planets at 0.5–100 d, 10 of 47 above 100 d at their exact period, and 205 of 331 multi-planet hosts. I froze its release controls but never scored them: 5,000 periodic, 1,000 sparse and 1,000 TTV injections, 5,000 ordinary sources, 500 KOI planets and 500 KOI false positives ([`docs/survey-method.md`](docs/survey-method.md)).

The design I adopted for v2 recovered 33 of 200 planets in a frozen 302-case cohort of injected and real planets, catalogue false positives, eclipsing binaries, and instrumental, inverted and scrambled curves. I deferred its 10,000-case gate ([`docs/dwarf-programme.md`](docs/dwarf-programme.md)).

### v3 calibration sample

I calibrate KeplerX on 23,127 cases that I built from real KBonus PSF Flat light curves ([`docs/keplerX-calibration-sample.md`](docs/keplerX-calibration-sample.md)).

10,045 of them are injected planets. I pass each through an emulator of KBonus's flattening, which reproduces the surviving transit depth within 0.3% on 613 confirmed planets, and dilute it by the star's share of the aperture. 3,841 of them reach information S/N 7.1 at 0.5–200 d. Another 1,499 are confirmed Kepler planets on 999 hosts, and the rest are negatives:

| Negatives | Cases |
| --- | ---: |
| uninjected lane hosts | 5,709 |
| real leakage from Kepler targets: 700 EB, 600 KOI false positive, 200 KOI planet | 1,500 |
| DR25-style inverted curves | 800 |
| scrambled curves | 400 |
| synthetic blends | 600 |
| synthetic eclipsing binaries | 600 |
| real artifact curves, plus 2,191 artifact copies | 600 |

I split the sample by target pixel file into a development half (11,667) and a holdout half (11,460), and the holdout stays sealed until I accept the pipeline. All numbers below come from the development half, in the runs of 2–3 November 2026. The full development-half study I began on 5 November is incomplete (148 of 11,667 cases).

### v3 results on development data

| Detection and vetting, 0.5–500 d (924 cases, PSF Flat) | |
| --- | ---: |
| 50% / 90% completeness, information S/N, detection | 7.6 / 11.6 |
| 50% / 90% completeness, information S/N, after vetting | 8.1 / 12.3 |
| Known and validated planets found and kept | 92 of 98 |
| Uninjected curves keeping a false alarm after vetting (lane-weighted) | 6.1% |
| Confirmed planets on unseen curves found at their period | 589 of 631 |
| ... of which vetting keeps | 98.0% |

My targets are 50% completeness at S/N 8.5 and 90% at S/N 12 after vetting. The binary gate removes 36.5% of the eclipsing binaries and 38.2% of the KOI false positives that survive the vetting score, and dismisses 0 of 580 injected planets and 1 of 583 confirmed ones. Together with PSF Flat, the SAP lane keeps 26% more injected planets, but I am still fitting its own vetting (`KeplerX/TODO.md`).

## Reproducibility

Every run binds its code, configuration and inputs by SHA-256 and writes receipts. [`results/`](results/) holds the frozen bindings, the catalogues and the full v1 outcome ledger, and I keep the detailed evidence (457,159 files, 181 GB) on my own discs.

Each KeplerX component keeps a pinned, unmodified copy of its upstream code next to its adapter and engine: TRASHDUMP and RECYCLEBin at `5ce20ac`, INCInERATOr at `6cbc239` and dynesty 3.1.0, pinned file by file in `KeplerX/upstream.json`. I accept the compiled C and Metal engines only when they reproduce the upstream output. The Detector runs about 100 times faster than the original code, with identical candidates.

```bash
bash KeplerX/run.sh setup     # locked Python 3.11 environment (uv)
bash KeplerX/run.sh doctor    # verify upstream pins and the environment
bash KeplerX/run.sh check     # lint and tests
bash KeplerX/run.sh prepare REQUEST.json OUTPUT
bash KeplerX/run.sh detect PREPARED OUTPUT
bash KeplerX/run.sh vet PREPARED DETECTIONS OUTPUT
bash KeplerX/run.sh localize PREPARED DETECTIONS VETTING REQUEST.json OUTPUT
bash KeplerX/run.sh batch MANIFEST.jsonl OUTPUT --workers 1
```

The GPU screen uses Metal on Apple silicon; set `KEPLERX_GPU=0` to run on the CPU. The calibration sample and the survey benchmarks are not in git, the light curves come from MAST, and each command needs a fresh output directory.

## Repository

| Path | Contents |
| --- | --- |
| `pipeline/` | the frozen v1 survey system: deterministic Rust detector, shallow BLS, vetting, catalogue |
| `dwarfs/` | the v2 M/K-dwarf programme: detector designs, cohorts, survey harness |
| `post_boi/`, `fast_triceratops/` | validation inputs, the joint quarter-response likelihood and the accelerated TRICERATOPS engine |
| `KeplerX/` | the v3 pipeline: Detector, Vetter, Localizator, Validator, photometry, calibration, runner, tests |
| `results/` | lean, verifiable records: v1 catalogues and outcome ledger, validation records, target lists |
| `docs/` | methods, protocols, studies and references ([`docs/references.md`](docs/references.md)) |
| `atlas/` | reference light curves of planets and their lookalikes from the literature |

## Limitations

- The v1 shallow detector has no controls, and many of its 2,438 BOIs* are false positives. KIC 10528996 b and c come from it.
- I have not yet determined which star in the aperture hosts the four planets I validated by multiplicity.

## Citation

> Betka, A. 2026, *Finding and validating 10 new exoplanets in the Kepler Bonus archival light curves*, https://adambetka.com/kepler-bonus-survey/, code: https://github.com/adambetka2/kepler-bonus

## License

MIT ([LICENSE](LICENSE)). Vendored upstream copies keep their own licences; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
