# Kepler Bonus survey

We selected 406,547 *Kepler* background sources for a transit search. These sources were recorded in the target pixel files of the primary *Kepler* mission, and their photometry was extracted by the Kepler Bonus project (KBonus; [Martínez-Palomera et al. 2023](https://arxiv.org/abs/2310.17733)). The survey consists of three campaigns. The main campaign, v3, covers all sources, and v1 and v2 are summarized below.

## Main campaign (v3)

The [full v3 catalogue](catalogue/v3/) includes [one row per BOI](catalogue/v3/candidates.parquet), [the individual detections and review flags](catalogue/v3/boi-members.parquet), and [the calibration datasets](catalogue/v3/calibration/). The [survey snapshot at `66aa89d`](https://github.com/adambetka2/kepler-bonus/tree/66aa89d16c9475597beba1ff53c5147533b01bb5) preserves the data and code used for the results below.

We submitted 250,923 flattened PSF light curves (PSF Flat) and 406,547 simple aperture light curves (SAP) for separate searches. The nominal period range was 0.5–500 d. Searches completed on 652,206 curves from 403,570 distinct stars. Preparation failed for 5,264 SAP curves, leaving 2,977 stars with no usable product.

Of 1,938,018 detections, 1,155 had unresolved vetting and 14,078 passed all applicable tests. The pixel analysis attributed 1,831 detections to the searched source. Merging products gives **1,408 KBonus objects of interest (BOIs) on 1,251 stars**. We paired detections on the same star when their periods differed by less than 0.1% and their epochs agreed within the longer transit duration, modulo the PSF Flat period. Either product can establish attribution. Both detected 456 BOIs, and both support the position for 423. There are 116 stars with multiple BOIs. Twelve signals match confirmed planet timings. Such matches leave the host uncertain in crowded fields.

The updated pixel fits changed 70 product decisions across the on-source threshold compared with [the earlier release](https://github.com/adambetka2/kepler-bonus/tree/13cb7943713b503d2dcf93edd16a20f163ad1a6f). The catalogue retains 1,392 BOI identifiers, retires 48 and adds 16. The search and vetting thresholds are unchanged. See the [attribution changes](catalogue/v3/attribution-changes.parquet) for the affected detections.

<img src="figures/pipeline.png" width="440">

**Fig. 1.** Number of light curves and signals at each stage of the pipeline for the two photometric products.

![](figures/periods.png)

**Fig. 2.** Period and multiple-event statistic (MES) of the signals in PSF Flat (left) and SAP (right). Panels a and b: period distribution of the detections, of the signals that passed vetting, and of the BOIs. Panels c and d: density of the detections. Panels e and f: the BOIs. The dotted lines mark the 372 d orbital period of *Kepler*.

![](figures/localization.png)

**Fig. 3.** Panels a and b show the significance of the fitted dimming across the sky. Panel c shows offsets from the matched host for KOI detections on distinct *Gaia* sources. Panel d shows attribution rates for KOIs and injections within the adopted flux limit. Error bars resample parent apertures.

Search and vetting recovered 1,611/1,919 (83.9%) detectable injections in PSF Flat and 1,934/2,433 (79.5%) in SAP. The fitted 50% points are S/N 7.85 and 8.36. Above 200 d the holdout contains only five and ten detectable injections. The December development sample reproduces the deployed coefficients. The third test was evaluated repeatedly on the holdout, and 228 of 972 SAP holdout hosts of known planets had been used in earlier development.

Of the known planets detected in either product, 1,273/1,287 passed vetting (98.9%). Removing those earlier hosts gives 996/1,009 (98.7%). Excluding every parent aperture used in either December development set or the earlier SAP known-planet benchmark gives 934/947 (98.6%). These are sensitivity checks on the historical split. Of the detections of injected eclipsing binaries, 33% in PSF Flat and 38% in SAP also passed. Weak long-period signals can be false alarms. The localization controls measure individual detections and cannot establish how many merged BOIs are contaminants.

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

The catalogue tables use Parquet. Sources are identified by their *Gaia* DR3 `source_id`, and epochs are given in BJD − 2454833. The folders `v1/`, `v2/`, and `v3/` contain the results of each campaign.

| File | Contents |
| --- | --- |
| `candidates` | BOIs |
| `held` | signals for which vetting was inconclusive |
| `dismissed` | signals rejected by vetting, with the reasons |
| `calibration/` | calibration sets, divided into development and holdout sets |
| `v3/passed` | the 14,078 signals that passed vetting, with their localization |
| `v3/boi-members` | 1,864 product detections with their final BOI, representative indicator (`selected`), position verdict and review flags |
| `v3/attribution-changes` | BOI membership and pixel evidence before and after the localization correction, for each on-source crossing |
| `v3/transits` | individual transits of the signals that passed the first two tests |
| `v3/curves`, `v3/sources` | attempts and completion states, input stellar parameters (`search_*`), raw FITS checksums, and observed quarters for stars with passing detections |
| `v3/stars` | later stellar estimates for sources with detections. Use `sources.search_density_solar` to reconstruct the search grid |
| `v3/reference/` | KBonus and target identifiers, KOIs and local *Gaia* offsets, parent TPF listings, example light curves, pixel images and sky grids for the figures |
| `v3/contamination` | KOI timing matches. The neighbor comparison requires distinct *Gaia* identifiers and peak significance ≥ 4 |
| `v3/calibration/localization-*` | empty phases, inverted controls, injected positions and fitted quarters including shifts and alternate TPF provenance |
| `v3/calibration/unchanged`, `fit-supplement` | all 180 excluded unchanged scrambles and the three omitted development detections needed for the original fits |
| `v3/validation` | historical false-positive calculations for 29 product detections. 15 match a current BOI product key |
| `v2/stars`, `v2/systems` | the searched M and K dwarfs, and the stars with more than one BOI |
| `v1/validation` | statistical validation of 125 signals |
| `planets` | the ten validated planets |

The calibration sets contain injected signals, known planets, and controls, including false positives and light curves without injected signals. The v1 set also includes 7000 injected signals and 5000 sources (`release`) that were prepared but not scored.

Join `boi-members` to `candidates` by `boi_id` and to `passed` by `(lane, signal_id)`. A product label alone can refer to distinct BOIs. For 13 paired BOIs only PSF Flat supports the position, so an SAP depth cannot safely be assigned to that source. Review flags cover 54 distinct BOIs, including 21 with a fitted depth above 36%, 7 with possible eclipse aliases and 15 with a missing first score in at least one product. The flags can overlap. They do not change selection.

The pixel model fits a common nonnegative flux drop across quarters. A stellar fit allows twice that star's nominal flux to accommodate the flux conversion uncertainty. The free fit uses the brightest star's allowance. We scan a 48 arcsec disk, refine separate peaks and stellar positions, and include each penalized solution in the free fit without its penalty. `offset_chi2` is the decrease in fit quality at the source. We require it to be below 11.83, both peak and source significance to reach 4, and the source to have strictly more than half the summed stellar weight. The weights depend on the assumed model. `pixel_drop` and `pixel_snr_at_star` describe the unconstrained measurement at the matched *Gaia* position.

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

After setup, `paper.py numbers` and `paper.py figures` run offline from the catalogue. Both use the complete holdout, including the bootstrap fits. The following commands reproduce the original 657,470 search requests and check the development fits across 243,652 calibration detections and 46,440 signal outcomes. The last command checks the position cut and rebuilds the product merge from the 14,078 passing detections.

```bash
cd pipeline
runtime/pipeline-environment/bin/python calibration/paper.py manifest ../catalogue ../manifest.jsonl
runtime/pipeline-environment/bin/python -m calibration.replay ../catalogue/v3/calibration
runtime/pipeline-environment/bin/python -m calibration.localization_export --check ../catalogue/v3
```

The manifest SHA-256 is `8a6037522e42590b99d4ff5d27c4b6328389464d9636e92916d4d19914f35d84`. A new search requires the FITS files. The `inputs` command is a maintainer export from the original survey and pixel archives. It is unnecessary for reproducing the paper. The `prior_sap` column marks known hosts with completed runs in the November SAP development benchmark. The `feasible` column marks injections within the stellar flux allowance. Repeated trials share apertures and use the same pixel response model for injection and recovery.

### Position sensitivity

The supplement [v3-position-checks.parquet](catalogue/v3-position-checks.parquet) contains the repeat fits for all 5,616 detections with signed source S/N of at least four. The `low` and `high` verdicts use 1.30344827586207 and 3 times the nominal flux instead of 2. They give 1,410 and 1,405 BOIs after merging. Five decisions change across the two tests. For the 1,831 accepted detections, `shifted_delta` tests the fitted source against a second search at the source motion on a shifted one-arcsecond grid with Nelder–Mead refinement. The largest value was 11.7762, below the cutoff of 11.83. These checks test the effects of the search and flux assumptions. They do not prove a global maximum or establish the true host.

To check the counts, run the following in the pipeline environment from `pipeline/`.

```python
import pandas as pd
from calibration.localization import merged

keys = ["lane", "signal_id"]
checks = pd.read_parquet("../catalogue/v3-position-checks.parquet")
cols = keys + ["source_id", "pixel_snr_at_star", "localization"]
cols += ["det_period", "det_t0", "det_tdur", "det_mes"]
p = pd.read_parquet("../catalogue/v3/passed.parquet", columns=cols)
p = p.rename(columns={f"det_{k}": k for k in ("period", "t0", "tdur", "mes")})
p = p.merge(checks, on=keys, how="left", validate="1:1")
assert p.pixel_snr_at_star.ge(4).equals(p.low.notna())
assert p.localization.eq("ON_STAR").equals(p.shifted_delta.notna())
print(p.shifted_delta.max())
p["boi_id"] = p.signal_id
for limit in ["low", "high"]:
    rows = p.assign(localization=p[limit].fillna(p.localization))
    print(limit, len(merged(rows)[0]))
```

## Citation

Betka, A. 2026, *Finding and statistically validating exoplanets in Kepler Bonus*, https://adambetka.com/finding-and-statistically-validating-exoplanets-in-kepler-bonus/, code: https://github.com/adambetka2/kepler-bonus

The code is available under the [MIT License](LICENSE), and the licenses of the included software are listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
