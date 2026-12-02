# Label-free performance estimation of ECG classifiers across institutions

Code, frozen protocols, amendments and aggregate results for an empirical evaluation of **whether the
operating-point performance (PPV, specificity, sensitivity, prevalence) of a deployed 12-lead ECG classifier
can be estimated at a new institution without target labels**.

The study compares established confidence-based and label-shift estimators (CBPE, CM-ATC, CM-DoC, EM prior
adaptation, BBSE, no adaptation) with a transparent guideline-anchored ECG-measurement rule and a
latent-physiology candidate. **It does not propose a new estimation method**: the simple rule was as good as or
better than the more complex latent model for PPV and specificity.

> Status: manuscript in preparation / under submission. Please cite the repository (see `CITATION.cff`) until
> the article is published.

## Design at a glance

| Item | Value |
|---|---|
| Datasets | CODE-15% (parts 0–2), CODE-test, CPSC-2018 (CinC 2020 denoised copy), ISP multi-expert, PNTD |
| Institutions | 4 (CODE, CPSC, ISP, PNTD); CODE-15% and CODE-test are the same telehealth network |
| Conditions | AF, 1st-degree AV block, RBBB, LBBB, sinus bradycardia, sinus tachycardia |
| Models | 1-D ResNet (~0.5 M parameters), 100 Hz, 10 s; 3 sources × 3 seeds = 9 models |
| Operating point | max-F1 threshold on source validation, never re-tuned on target labels |
| Stages | development (CPSC models) → confirmatory (CODE-15% models, protocol v1 frozen before training) → held-out site PNTD (protocol v2 frozen before any PNTD score) |
| Eligible problems | 33 / 45 / 48 (model × condition × target, ≥15 target positives) |

## Main results (mean absolute error; held-out site PNTD, corrected re-analysis v2.2)

| Metric | Rule reference | Latent-physiology | CBPE | CM-ATC |
|---|---|---|---|---|
| PPV | **0.131** | 0.151 | 0.265 | 0.288 |
| Specificity | **0.005** | 0.009 | 0.020 | 0.019 |
| Sensitivity | 0.270 | 0.153 | 0.110 | **0.107** |
| Prevalence | 0.056 | 0.040 | 0.032 | **0.031** |

* Rule − CBPE PPV error, institution-crossed bootstrap: −0.231 [−0.453, −0.072]; rule better in 9/9 observed
  source–target pairs (pairs share institutions; exploratory, added after site results were seen).
* Latent − rule PPV error, PNTD patient-level bootstrap: +0.020 [+0.012, +0.028] (favours the simple rule).
* No estimator dominates all metrics. Full tables: `paper/tables/`, figures: `paper/figures/`.

## Protocol deviations (all disclosed, originals kept)

| Version | Change | When |
|---|---|---|
| v1.1 | exact-duplicate CPSC/CODE recordings grouped before train/validation split | before outcomes interpreted |
| v1.2 | 131 ISP records at 1000 Hz re-processed (had been read as 500 Hz); metrology re-derived | before outcomes interpreted |
| v2.1 | PNTD sinus-bradycardia threshold: code used 60 bpm, protocol specified 50 bpm (bug fix) | **after** PNTD scores were inspected |
| v2.2 | sinus tachycardia at Brazilian sites: `>100` → `≥100` bpm as specified by the guideline | **after** PNTD scores were inspected |

Because v2.1/v2.2 followed inspection of PNTD results, the PNTD numbers are a *corrected re-analysis*, not an
untouched external confirmation. Before v2.1 the pre-registered primary criterion was not met
(P = 0.89 vs CBPE). See `protocol/` (frozen protocols with SHA-256 hashes and as-run evaluator copies) and
`docs/RESEARCH_LOG.md`.

## Repository layout

```
src/                 pipeline (preprocessing, features, training, estimators, evaluation, statistics)
  paths.py           ECG_ROOT / ECG_DATA configuration
protocol/            frozen protocols v1, v2, amendments v2.1, v2.2, SHA-256 files, as-run code copies
results/             aggregate outputs only (per-problem estimates, bootstrap replicates, summaries)
  v07_dev_cpsc/          development stage
  v13_confirm_v2.2/      confirmatory stage (current)
  v13_pntd_v2.2/         held-out site PNTD (current)
  v09_final_pntd/        original PNTD run (contains the SB bug; kept for transparency)
  v10_pntd_v2.1_bugfix/  after amendment v2.1
  v11_patient_bootstrap/ 100 patient-level bootstrap replicates + summary.csv
  site_level_*.csv       institution-crossed bootstrap / leave-one-institution-out
paper/               build_tables_figures.py, generated tables (CSV/JSON) and figures (PNG, 300 dpi)
docs/                research log, data audit, statistical-dependence notes, sources
logs/                original run logs
```

Not included (licensing / size): raw ECG data, per-record features (`data_proc/`), per-record model scores
(`scores_*.npz`) and model weights (`*.pt`). The ISP dataset is CC BY-NC 4.0; record-level derivatives are
therefore not redistributed under this repository's licence.

## Reproducing

### 1. From the included aggregate results (minutes, no raw data)

These scripts write their outputs next to the archived ones (overwriting them with identical values up to
floating-point rounding); run them in a fresh clone if you want to compare.

```bash
pip install -r requirements.txt
python src/primary_analysis.py results/v13_pntd_v2.2/estimates_long.csv      # cluster-bootstrap MAE + primary contrast
python src/rule_control_analysis.py results/v13_pntd_v2.2/estimates_long.csv
python src/summarize_patient_bootstrap.py                                     # Table 5 from bootstrap replicates
```

### 2. Full pipeline (raw data required)

Download the datasets into `data_raw/` (or set `ECG_DATA`):

| Dataset | DOI | Licence |
|---|---|---|
| CODE-15% | [10.5281/zenodo.4916206](https://doi.org/10.5281/zenodo.4916206) | CC BY 4.0 |
| CODE-test | [10.5281/zenodo.3765780](https://doi.org/10.5281/zenodo.3765780) | CC BY 4.0 |
| CPSC-2018 (CinC 2020, denoised) | [10.5281/zenodo.6362422](https://doi.org/10.5281/zenodo.6362422) | CC BY 4.0 |
| ISP multi-expert ECG | [10.5281/zenodo.13335524](https://doi.org/10.5281/zenodo.13335524) | CC BY-NC 4.0 |
| PNTD | [10.5281/zenodo.20127830](https://doi.org/10.5281/zenodo.20127830) | see record |

Expected sub-folders are those read in `src/preprocess.py` (`code15/`, `codetest/`, `cpsc/`, `isp/`, `pntd/`).

```bash
export ECG_ROOT=$PWD ECG_DATA=$PWD/data_raw
python src/preprocess.py codetest; python src/preprocess.py isp; python src/preprocess.py cpsc; python src/preprocess.py pntd
for p in 0 1 2; do python src/preprocess.py code15 $p; done
python src/dedup.py
python src/validate_isp_delineation.py                      # measurement metrology vs ISP expert fiducials
for s in 0 1 2; do
  python src/train.py --source code15 --seed $s --epochs 15 --patience 4 --max_train 30000 --targets cpsc,isp,codetest
  python src/train.py --source cpsc   --seed $s --epochs 40 --patience 8 --targets isp,codetest,code15
  python src/train.py --source isp    --seed $s --epochs 60 --patience 10 --targets cpsc,codetest,code15
done
python src/rescore.py v02_models <model_tag> pntd           # add PNTD scores to each stored model
python src/evaluate.py --run v02_models --out <name> --sources <src> --targets <tgt>
python src/patient_bootstrap.py --B 100 --out v11_patient_bootstrap
python src/site_level_analysis.py
python src/rater_band.py
python paper/build_tables_figures.py
```

Training is stochastic on GPU; re-trained models will differ slightly from the archived ones. The archived
tables were regenerated from the stored per-record outputs with `paper/build_tables_figures.py` and matched the
published tables exactly (floating-point differences ≤ 2e-16).

## Known limitations

Four institutions only; partial circularity between measurement-defined diagnoses and the rule reference;
PNTD labels extracted from Portuguese report text with fixed rules (not manually validated); ISP fiducials used
both for metrology and as a target site; the 60 bpm SB threshold at ISP is assumed; CBPE/CM-ATC/CM-DoC are
re-implementations, not the authors' official code; one compact CNN family.

## Use of AI assistants

Code and documentation were developed with the assistance of Anthropic Claude (programming, literature checks and
language editing). The author reviewed the outputs and takes full responsibility for the content.

## Licence

Code: MIT (see `LICENSE`). Aggregate results, tables and figures: CC BY 4.0. The underlying datasets remain
under their original licences and are not redistributed here.

## Author

Bilgehan Uyar — Department of Electrical and Electronics Engineering, Ege University, İzmir, Türkiye
· ORCID [0009-0000-6557-7896](https://orcid.org/0009-0000-6557-7896)
