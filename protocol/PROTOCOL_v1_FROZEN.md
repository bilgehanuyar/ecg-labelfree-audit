# Frozen protocol v1 (frozen 2026-10-26 ~18:30 TRT, BEFORE any CODE-15-source model was trained)

Purpose: confirmatory evaluation of label-free performance estimators on (source, target) pairs never inspected during development.
Development-only (already inspected): all CPSC-source and ISP-source results (pilots v03_eval_pilot*).
Confirmatory: CODE-15-source models (3 seeds) -> targets CPSC, ISP, CODE-test.

Fixed elements (no change allowed after freezing):
- DL model: ResNet1d (src/models.py), 100 Hz, 10 s, BCE with sqrt pos-weight, AdamW 1e-3, cosine, early stop on source-val mean AUROC; CODE-15 parts 0-2, patient split 80/20 (md5 hash), max_train=30000, epochs=15, patience=4; seeds 0,1,2.
- Decision threshold: max-F1 on source validation.
- Instrument: src/physio_features.py with qrs_frac=0.05, p_frac=0.2 (tuned on ISP fiducials dev half only).
- LPM settings: METRO hr (0,2), pr_ms (0,12), qrs_ms (-14,20); eps=0.05; grids as in evaluate.LPM_CFG;
  guideline thresholds: SB 50 bpm for CODE sites (Brazilian SBC guideline), 60 elsewhere; ST 100; 1dAVb 200 ms; BBB 120 ms.
- Methods compared: Source, BBSE, LS-EM, CBPE, CM-ATC, CM-DoC, Mix-z, Instr-prev, Joint-prev, PA-EM(ci/copula),
  PA-EM-joint(ci/copula), Rule-ref, Rule-ref(calib), LPM, LPM(src-def).
- Problems: conditions annotated at both source and target with >=15 target positives.
- Primary endpoints: MAE of PPV, specificity, prevalence, sensitivity (separately), cluster bootstrap over (target, condition).
- Pre-specified hypotheses:
  H2: physiology-anchored estimators (Rule-ref(calib), LPM, PA-EM-joint) have lower PPV and specificity MAE than the best confidence-based estimator (min of CBPE, CM-ATC, CM-DoC).
  H4: LPM has lower PPV MAE than Rule-ref(calib) for conditions with noisy instruments (1dAVb, RBBB, LBBB).
  H5: No label-free estimator achieves sensitivity MAE < 0.10.

## Amendment v1.1 (before any CODE-15-source result was produced)
- Data-integrity fix: exact duplicate recordings found (CPSC: 250 groups with different record IDs and identical labels;
  CODE-15: 21+ groups, partly across patient IDs). Splits now use split_group = patient id united with duplicate links
  (src/dedup.py -> data_proc/split_groups.csv). No cross-site duplicates found. CPSC-source models retrained with the fixed split.
- ISP has no patient identifiers (one record per ID): possible within-patient repeats cannot be excluded (limitation).

## Amendment v1.2 (bug fix, 2026-10-26 ~19:20)
- ISP preprocessing assumed 500 Hz for all records; 131 ISP records are 1000 Hz (header). Fixed (resample from header fs),
  ISP re-processed, delineator metrology re-derived on the ISP dev half (odd IDs): QRSd bias -10.0 ms, robust SD 18.5 ms;
  PR bias +5.0 ms, robust SD 11.1 ms (test half: -10.9/19.3 and +6.2/11.1). METRO updated accordingly; method otherwise unchanged.
- All results involving ISP (as source or target) produced before this fix are discarded and recomputed.
