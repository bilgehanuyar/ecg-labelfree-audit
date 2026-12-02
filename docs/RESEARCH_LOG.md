# Research log — Label-free auditing of deployed ECG AI across hospitals

Chronological log of the analysis. Original working paths (`/home/claude/proj`, `/home/claude/data`) are now configured via `src/paths.py`.

## 0. Compute environment
- 2 CPU cores, 7 GB RAM, no GPU. physionet.org and figshare were not reachable, so Zenodo copies of the datasets were used (see DATA_AUDIT.md).


## 1. Hypotheses (frozen before multi-seed runs)
- H1: class-conditional distributions of physiological measurements p(m|y) are more site-invariant than those of DL logits p(z|y).
- H2: anchoring on m gives better label-free estimates of prevalence and PPV than confidence-based estimators (CBPE, CM-ATC, CM-DoC) and pure label-shift estimators (BBSE, LS-EM).
- H3: within-class dependence between z and m (both see the same physiology) biases the conditional-independence latent-class model; transporting the source dependence (copula) reduces the bias.
- Strong simple control: "Rule-ref" = use the clinical rule on m as a silver-standard label. If Rule-ref is as good as the latent-class model, the method contribution is NOT supported.

## 2. Data audit (see DATA_AUDIT.md)
## 3. Experiments
### E0 — instrument validation vs expert delineation (ISP, 1527 records with lead-II fiducials)
- Hypothesis: a simple multi-lead template delineator measures QRSd and PR with clinically usable agreement.
- Decision affected: whether m can be a credible physical instrument.
- Result (dev half, odd IDs, tuned 1 threshold each): QRSd r=0.75 bias −13 ms; PR r=0.73 bias ≈0 ms. Chosen qrs_frac=0.05, p_frac=0.2. Note: ISP fiducials therefore = instrument-development data (no diagnostic labels used).
### E1 — pilot (1 CPSC model, seed 0; targets ISP, CODE-test) — DEVELOPMENT ONLY
- CPSC val AUROC 0.985 → ISP 0.930 → CODE-test 0.811 (real shift).
- Observed label-definition shift: CPSC "RBBB" includes incomplete RBBB (median QRS 115 ms vs 130–139 ms at ISP/CODE): true target PPV 0.11–0.19 while CBPE predicted ≈0.72; physiology-anchored estimators and Rule-ref detect it.
- Rule-ref is a strong control (best PPV/spec MAE in the pilot) → must be beaten.
- Negative-class composition shift (e.g., RBBB 27% at CPSC vs 3% at targets) violates invariance of p(m|y=0) for LBBB → motivates joint multi-label latent states.

### E2 — data integrity fixes (before confirmatory results were interpreted)
- Duplicate recordings (CPSC 250 groups, CODE-15) -> duplicate-aware split groups (amendment v1.1).
- ISP: 131 records at 1000 Hz were processed as 500 Hz (time-stretched) -> fixed; metrology re-derived (amendment v1.2).
  Found because CODE-15 model "SB" predictions at ISP had implausible PPV and HR 25–48 bpm records were labelled "SR".
- PNTD amplitude: sample × sensibilidade = µV (consistent across 5 device configurations: fs 300/500/600/1000 Hz).

### E3 — confirmatory, CODE-15 model seed 0 -> CPSC, ISP, CODE-test (frozen v1 methods, after fixes)
- Hypothesis H2 (anchored < confidence-based on PPV/spec): PPV MAE PA 0.115 / PA-EM(ci) 0.112 / Rule-ref 0.129 vs CBPE 0.261, CM-ATC 0.273, CM-DoC 0.261; spec 0.003 vs 0.008–0.009. Supported (seed 0).
- Sensitivity: PA (LPM) 0.123 vs CBPE 0.163 (CIs overlap). Prevalence: LS-EM best (0.027), PA 0.039.
- New mechanism: CODE-15 labels are semi-automatic and noisy -> calibration on the source validation inherits the source label noise -> confidence-based PPV is strongly underestimated at gold-standard targets ("label-noise shift").
- Inter-rater truth band (CODE-test 5 rater groups; ISP 7 cardiologists): the true PPV/sensitivity of the same model varies by up to 0.2–0.5 depending on the rater (e.g., ISP ST sensitivity 0.29–0.80). Estimation errors must be judged against this band.

### Next decisive experiments (and the decision each changes)
1. Seeds 1–2 + CPSC/ISP source models (are E3 effects stable across seeds and source sites?).
2. PNTD final test under frozen protocol v2 (does the PPV/spec advantage replicate on a never-seen multi-device site?) -> decides whether the paper's main claim stands.
3. Coverage of LPM knowledge-uncertainty intervals (decides whether we can claim usable uncertainty).

### E4 — External review finding + amendment v2.1 bug fix (2026-10-27)
- Independent review found PROTOCOL_v2 (SB < 50 bpm at PNTD) vs code mismatch (GUIDE['SB'] lacked 'pntd' -> 60 bpm).
- Full protocol-vs-code audit (protocol/AMENDMENT_v2.1_BUGFIX.md): this was the only mismatch affecting results; ST >=100 vs >100 boundary noted.
- Re-run with stored model scores (no retraining): results/v10_pntd_v2.1_bugfix. 4 896 rows compared with v09: only 70 rows changed
  (SB x {LPM, Rule-ref(calib)}); all truths and all other estimators identical -> deterministic, fix is isolated.
- SB on PNTD: LPM PPV MAE 0.528 -> 0.059; Rule-ref(calib) 0.532 -> 0.113 (matches the reviewer's 0.532 -> 0.113).
- Pre-registered primary criterion after fix: PA vs CBPE P=0.996, vs CM-ATC P=1.000 (PPV); specificity 0.998 / 0.999.
  This is a corrected re-analysis of an ALREADY INSPECTED test, not a new independent confirmation.
- Matched simple control (Rule composite = guideline-threshold rule + metrology bias; naive rule for AF):
  PNTD PPV 0.131 vs PA 0.149 (P(PA better)=0.12); specificity 0.0048 vs 0.0084 (P=0.003). Confirmatory set: PPV 0.129 vs 0.120 (P=0.64).
  => the advantage over confidence-based estimators is delivered by the simple physiological rule; no method novelty for LPM.
- Site-pair analysis (9 source->target pairs, dev+confirm+PNTD): PA and the Rule composite beat CBPE and CM-ATC on PPV and
  specificity in 9/9 pairs (Wilcoxon p=0.004); PA beats the rule on PPV in only 3/9, on specificity 1/9; PA beats the rule on
  sensitivity 7/9 and prevalence 9/9, but not CBPE (5/9).
- Patient-level bootstrap (PNTD patients resampled, same resample for all 48 problems, truths + estimates recomputed):
  intervals are narrow (e.g., PPV PA 0.148 [0.138, 0.157]) -> target-sampling noise is not the limiting uncertainty;
  the limiting units are sites / source models (only 3 sources, 4 targets, 1 final site). Problem-level P-values overstate certainty.

### E5 — final limited audit (2026-10-27)
- Amendment v2.2 (ST >= 100 at Brazilian sites) applied via ST-only re-runs merged into results/v13_*; old tables kept.
- Discretisation sensitivity LPM(cell) for SB/ST (results/v14_*): no material change.
- Patient bootstrap: replicates 0–49 ST rows recomputed under v2.2 (bootST_v2.2_*), 50–99 run fully under v2.2.
- Institution-level crossed bootstrap + leave-one-institution-out (results/site_level_analysis.csv).
- Experimental phase closed; manuscript tables and figures generated from these results only (paper/build_tables_figures.py).
