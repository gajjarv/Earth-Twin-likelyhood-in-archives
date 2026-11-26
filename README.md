# Earth-twin searchability in the Kepler and TESS archives

This is a sensitivity assessment, not a new transit search. It reproducibly asks which archival targets could support a search for a one-Earth-radius planet at 1 AU around a Sun twin, and how that compares with a one-Earth-mass Roman microlensing forecast. See the [full report](docs/Earth_twins_relaxation_ladder.pdf).

## Reproduce the report numbers

Use Python 3.9 or 3.10. This quick route uses the committed, frozen public-catalog extracts and per-target model outputs. It does not download or search light curves.

```sh
git clone https://github.com/gajjarv/Earth-Twin-likelyhood-in-archives.git
cd Earth-Twin-likelyhood-in-archives
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python tools/reproduce.py --check
```

This creates `results/headline.json` and `results/catalog_matches.csv`. The latter gives the catalog IDs, catalog dispositions, radius, period, orbit and flux under every host and planet cut. A catalog entry is not confirmation or a detection in this study.

| Headline quantity | Reproduced value |
| --- | ---: |
| Kepler archive targets | 200,038 |
| Kepler Sun twins after quality cuts | 9,627 |
| Kepler Sun twins with expected central-transit MES ≥7.1 | 128 (0.064% of archive targets) |
| Kepler three-transit window-weighted targets | 97.15 equivalents |
| TESS Sun twins in at least one detector footprint | 365,060 |
| TESS Sun twins with nonzero modeled joint three-transit sensitivity at MES ≥7.1 | 22 (0.0060% of footprint Sun twins, not of all TESS light curves) |
| TESS three-transit phase-weighted targets | 0.994 equivalents |
| Roman, one Earth mass at 1 AU, Sun-mass host class | 0.257 expected detections per unit occurrence |

The Kepler MES cutoff uses the central-transit expectation and NASA's phase-averaged one-sigma-depth product; the three-transit window is a separate weighting, not an epoch-by-epoch sensitivity calculation. The TESS result uses a seeded phase model with sector coverage and measured or magnitude-interpolated noise. These are conditional sensitivity metrics, not discoveries or calibrated odds of finding a new planet. Roman is a design-based forecast for mass, not a radius-based search of existing data. The catalog-count box at the strict corner uses 0.9–1.1 Earth radii and 0.9–1.1 AU, whereas sensitivity is evaluated at exactly one Earth radius and 1 AU.

## Recompute the upstream sensitivity models

For a clean reproduction use the frozen catalogs in `data/` and the committed TESS sector caches; do not refresh the live catalog with the optional `data/fetch_*.py` scripts unless you want a different snapshot. The commands below overwrite intermediate model outputs in your checkout. Run them in a separate clone if you want to keep the reference files untouched.

```sh
# Kepler: pinned NASA model, stellar selection and per-target archived detection metrics
python tools/fetch_inputs.py kepler
python kepler/01_select_stars.py
python data/fetch_pdm.py kepler/suntwin_kepids.txt
python kepler/02_completeness.py
python kepler/03_detections_and_eta.py
python kepler/04_relax_ladder.py

# TESS: download the exact archived SPOC RMS-CDPP inputs and validate their checksums
python tools/fetch_inputs.py tess
python tess/01_build_cdpp.py
python tess/02_completeness.py
python tess/04_relax_ladder.py

# Roman: pinned published model input
python tools/fetch_inputs.py roman
python roman/01_roman_forecast.py
python roman/02_relax_ladder.py

# Check the headline results after the recomputation
python tools/reproduce.py --check
```

The Kepler metrics are about 19,000 public FITS files (allow roughly 25 GB). The download is resumable. The TESS noise tables are also fetched rather than committed; their exact archive filenames and SHA-256 digests are in `data/tess_cdpp_manifest.tsv`. Rerunning the relaxation grids is substantially slower than reproducing the headline table. `snapshots/kepler_ladder_hosts.parquet` is the frozen, minimal host-property slice used to reproduce the catalog memberships; `snapshots/ladder_searchable_stars.csv` is a reference output of the approximate relaxation ladder, not the file-based strict Kepler result.

## Sources and credit

- [NASA Exoplanet Archive: Kepler DR25 completeness products](https://exoplanetarchive.ipac.caltech.edu/docs/Kepler_completeness_reliability.html) and [NASA KeplerPORTs](https://github.com/nasa/KeplerPORTs). The published NASA code is fetched at a pinned commit, under its upstream terms.
- [Berger et al. (2020), Gaia-based Kepler stellar properties](https://vizier.cds.unistra.fr/viz-bin/VizieR?-source=J/AJ/159/280). The stellar-property tables are included as archived research data.
- [MAST: TESS Input Catalog](https://archive.stsci.edu/missions-and-data/tess) and [TESS bulk SPOC products](https://archive.stsci.edu/tess/bulk_downloads.html). The frozen TIC/CTL and TOI subsets, DR25 stellar table, and KOI subsets are derived from public mission catalogs. The measured noise is from the SPOC RMS-CDPP products.
- [Penny et al. (2019) simulations](https://doi.org/10.3847/1538-4365/aafb69), [underlying tables](https://github.com/mtpenny/wfirst-ml-figures), and [Roman 2025 survey design report](https://assets.science.nasa.gov/content/dam/science/missions/rst/science/ROTAC-Report-20250424-v3.pdf). The archived grid is fetched at a pinned commit; the host-class scaling is this report's approximation.
