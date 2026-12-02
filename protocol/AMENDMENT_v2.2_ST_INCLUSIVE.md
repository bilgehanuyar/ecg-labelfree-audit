# Amendment v2.2 — inclusive sinus-tachycardia threshold (2026-10-27; PNTD results already inspected)

Issue: PROTOCOL_v2 states "SBC 2022 (SB <50 bpm, ST >=100 bpm)" for PNTD; the code compared u > 100 (exclusive).
Records with measured HR exactly 100.0 bpm (a consequence of 400 Hz RR quantisation, RR = 600 ms):
PNTD 20 (3 labelled ST), CODE-test 1, CODE-15 p0–2 84, ISP 5, CPSC 27.
Fix: inclusive threshold (theta - 1e-6) for ST at the Brazilian SBC sites (code15, codetest, pntd); AHA ">100" kept elsewhere.
Affected estimators: LPM, LPM(src-def), Rule-ref(calib) for ST only (naive Rule-ref keeps its frozen v1 definition HR>100).
Re-runs (stored model scores, no retraining): results/v12_ST_v2.2_pntd, results/v12_ST_v2.2_confirm;
merged tables: results/v13_pntd_v2.2, results/v13_confirm_v2.2 (src/merge_st_amendment.py). Old tables kept.

Impact (MAE over affected ST problems; truth identical):
- PNTD: LPM PPV 0.134 -> 0.148, prevalence 0.025 -> 0.035; Rule-ref(calib) PPV 0.136 -> 0.142. 86/612 ST rows changed.
- Confirmatory: LPM PPV 0.035 -> 0.050, sensitivity 0.033 -> 0.091 (CODE-test ST). 66/612 rows changed.
Discretisation note (found during this audit): LPM uses a 1-bpm latent grid; a node at exactly the threshold represents
[99.5, 100.5), so ">" vs ">=" moves the effective cut by 1 bpm. A grid-cell-fraction variant (LPM(cell), node counted 50 %)
was run as a sensitivity analysis for SB/ST (results/v14_SBST_cell_*): PNTD ST PPV 0.141 vs 0.148, SB PPV 0.075 vs 0.059;
no conclusion changes. Interpretation: knowledge-anchored estimates are sensitive (±0.01–0.06 MAE) to how a guideline boundary is
operationalised — itself a reportable limitation.
Patient-level bootstrap: ST rows of replicates 0–49 recomputed under v2.2 (bootST_v2.2_*.csv); replicates 50–99 run fully under v2.2.
