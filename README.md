# Kepler Bonus survey

We searched the light curves of 406,547 *Kepler* background sources for transiting planets. These sources were recorded in the target pixel files of the primary *Kepler* mission, and their photometry was extracted by the Kepler Bonus project (KBonus; [Martínez-Palomera et al. 2023](https://arxiv.org/abs/2310.17733)). The survey consists of three campaigns. The main campaign, v3, covers all sources, and v1 and v2 are summarized below.

## Main campaign (v3)

We used two photometric products, the flattened PSF photometry (PSF Flat, 250,923 sources) and the simple aperture photometry (SAP, all sources), and searched for periods of 0.5–500 d. Of the 1,938,018 detections, 14,078 signals passed five vetting tests, and 1440 signals around 1281 stars were attributed to their source in the *Kepler* pixels. We refer to them as KBonus objects of interest (BOIs). Of these, 466 were found in both products, with periods that agree within 0.1%, and 118 stars host more than one. For six of these stars, the two BOIs are probably the same signal, as their periods in the two products differ by only 0.1–0.4%. The BOIs include 12 confirmed *Kepler* planets that were rediscovered in the search.

<img src="figures/pipeline.png" width="440">

**Fig. 1.** Number of light curves and signals at each stage of the pipeline for the two photometric products.

![](figures/periods.png)

**Fig. 2.** Period and multiple-event statistic (MES) of the signals in PSF Flat (left) and SAP (right). Panels a and b: period distribution of the detections, of the signals that passed vetting, and of the BOIs. Panels c and d: density of the detections. Panels e and f: the BOIs. The dotted lines mark the 372 d orbital period of *Kepler*.

![](figures/localization.png)

**Fig. 3.** Localization of the signals. Panels a and b: S/N of a transit signal at each position, for a signal that originates from its source and for one that originates from Kepler-11. Panel c: distance between the best position and the host star for transits of KOIs detected in the light curves of neighboring sources. Panel d: fraction of signals attributed to the source, as a function of the distance of the star from which they originate.

We evaluated the search and vetting with planets injected into real light curves, using a holdout set that was not used to develop the vetting. When vetting is included, the detection efficiency reaches 50% at S/N = 7.86 in PSF Flat and 8.36 in SAP. Of the known *Kepler* planets detected in at least one product, 98.9% passed vetting. Of the signals detected from injected eclipsing binaries, 34% in PSF Flat and 38% in SAP also passed, and some of the weak long-period BOIs are likely false alarms. We expect that approximately 100 of the BOIs originate from a neighboring *Gaia* star.

![](figures/efficiency.png)

**Fig. 4.** Recovery of the injected planets as a function of orbital period and expected S/N (panels a and b), and fitted efficiency of the search and of the search and vetting (panel c).

![](figures/vetting.png)

**Fig. 5.** Vetting of the holdout set. Panels a and b: score of the first test, relative to its threshold. Panel c: fraction of the signals that passed the first two tests (open symbols) and all tests (filled symbols). Panel d: the same for the fraction of light curves with at least one passing signal.

## Campaigns v1 and v2

| | v1 | v2 |
| --- | --- | --- |
| Sample | 406,547 sources | 57,889 M and K dwarfs |
| Photometry | PSF Flat, PSF and SAP | SAP, corrected for dilution |
| Periods | 0.2–1000 d | 0.5–100 d |
| Signals | 99,505 | 17,940 |
| BOIs | 989 around 892 stars | 663 around 473 stars |

A second detector used in v1, which was less well calibrated, resulted in 2438 further candidates (BOI*). We statistically validated ten planets with TRICERATOPS ([Giacalone et al. 2021](https://arxiv.org/abs/2002.00691)), seven of them with a likelihood adapted to the *Kepler* quarters:

| Planet | *P* [d] | *R* [R⊕] | FPP [%] | Campaign |
| --- | ---: | ---: | ---: | --- |
| KIC 8745833 b | 4.566 | 4.97 | 0.455 | v1 |
| KIC 8878385 b | 5.905 | 3.45 | 0.276 | v1 |
| KIC 10528996 c | 8.556 | 2.05 | 0.574 | v1 |
| KIC 10528996 b | 13.745 | 2.84 | 0.659 | v1 |
| KIC 6699887 b | 15.114 | 2.66 | 0.696 | v1 |
| KIC 4829494 b | 16.11 | 7.51 | 1.333 | v1 |
| KIC 6699887, 47.69 d | 47.69 | 2.50 | 0.39 ᵃ | v1 |
| KIC 6267058, 11.79 d | 11.79 | 3.32 | 0.37 ᵃ | v2 |
| KIC 6267058, 16.74 d | 16.74 | 2.82 | 0.43 ᵃ | v2 |
| KIC 6267058, 29.31 d | 29.31 | 4.25 | 0.48 ᵃ | v2 |

ᵃ Validated by multiplicity. The star in the aperture that hosts these planets was not determined.

## Catalogue

All tables are in the Parquet format. Sources are identified by their *Gaia* DR3 `source_id`, and epochs are given in BJD − 2454833. The folders `v1/`, `v2/`, and `v3/` contain the results of each campaign.

| File | Contents |
| --- | --- |
| `candidates` | BOIs |
| `held` | signals for which vetting was inconclusive |
| `dismissed` | signals rejected by vetting, with the reasons |
| `calibration/` | calibration sets, divided into development and holdout sets |
| `v3/passed` | the 14,078 signals that passed vetting, with their localization |
| `v3/transits` | individual transits of the signals that passed the first two tests |
| `v3/curves`, `v3/stars` | the searched light curves and the stellar parameters |
| `v3/contamination` | signals of KOIs detected in neighboring sources, with the localization of the source and of the KOI host |
| `v3/calibration/localization-*` | tests of the localization: transits injected at the source or at a neighboring star, the S/N without a transit, and the signals of the inverted light curves |
| `v3/validation` | false-positive probabilities of 29 signals |
| `v2/stars`, `v2/systems` | the searched M and K dwarfs, and the stars with more than one BOI |
| `v1/validation` | statistical validation of 125 signals |
| `planets` | the ten validated planets |

The calibration sets contain injected signals, known planets, and controls, including false positives and light curves without injected signals. The v1 set also includes 7000 injected signals and 5000 sources (`release`) that were prepared but not scored.

## Software

The transit-search software of the main campaign is based on or inspired by [TRASHDUMP and RECYCLEBin](https://github.com/robertfwilson/trashdump), [INCInERATOr](https://github.com/juliemoqs/incinerator), [TRICERATOPS](https://github.com/stevengiacalone/triceratops), [batman](https://github.com/lkreidberg/batman), [dynesty](https://github.com/joshspeagle/dynesty), [juliet](https://github.com/nespinoza/juliet), [PyTransit](https://github.com/hpparvi/PyTransit), [wotan](https://github.com/hippke/wotan), [lkprf](https://github.com/lightkurve/lkprf), [lamatrix](https://github.com/christinahedges/lamatrix), [Lightkurve](https://github.com/lightkurve/lightkurve), and [Astropy](https://www.astropy.org).

| Folder | Contents |
| --- | --- |
| `pipeline/` | light-curve preparation, transit search, vetting, localization, and calibration of the main campaign |
| `pipeline/cuda/` | search and vetting in C and CUDA, used for the full sample |
| `campaigns/` | code of v1 and v2 |
| `tools/` | statistical validation and TESS photometry |

```bash
bash pipeline/run.sh setup    # Python environment
bash pipeline/run.sh check    # tests
pipeline/runtime/pipeline-environment/bin/python pipeline/calibration/paper.py numbers   # the numbers of the paper
pipeline/runtime/pipeline-environment/bin/python pipeline/calibration/paper.py figures   # its figures, in figures/
make -C pipeline/cuda         # C and CUDA program
```

The pipeline reads the KBonus data from `pipeline/data/`, or from the folder named by the environment variable `KBONUS_DATA`: `index.sqlite`, the light curves in `kbonus/lc2/`, the target pixel files in `pixels/kepler/`, `reference-catalogues/`, and `kepler-planets/`. The calibration samples and the *Gaia* field are read from `pipeline/data/`. The code of v1 and v2 expects the two halves of the light curves in `volume-even/` and `volume-odd/` of its campaign folder, and local paths in its records are written as `$KBONUS_*` placeholders.

`paper.py` computes the numbers and figures of the paper from `catalogue/`. The numbers on the sample and on the localization method, the example light curve and the two sky maps also read the KBonus data and the localizer's results.

## Citation

Betka, A. 2026, *Finding and statistically validating exoplanets in Kepler Bonus*, https://adambetka.com/finding-and-statistically-validating-exoplanets-in-kepler-bonus/, code: https://github.com/adambetka2/kepler-bonus

The code is available under the [MIT License](LICENSE), and the licenses of the included software are listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
