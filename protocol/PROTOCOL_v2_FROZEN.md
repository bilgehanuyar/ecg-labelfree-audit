# Frozen protocol v2 — independent final test on PNTD (frozen 2026-10-26 20:40 TRT; no PNTD model output inspected)

Site: PNTD (Zenodo 10.5281/zenodo.20127830), Brazil, 8 states, chronic pulmonary disease cohort, multiple devices
(fs 300/500/600/1000 Hz), 9 371 processed records / 8 529 patients. Never used for any design decision.
Seen before freezing: label counts only (AF 479, 1dAVb 369, RBBB 493, LBBB 411, SB 114, ST 777), feature sanity
(instrument vs reported HR/PR/QRS), amplitude scaling. Labels: blind text rules in preprocess.pntd_labels on the
cardiologist conclusion (written before any PNTD output).

Models: all 9 frozen models (CODE-15 s0–2, CPSC s0–2, ISP s0–2) scored with src/rescore.py; thresholds = source-val max-F1.
Guideline for PNTD: Brazilian SBC 2022 (SB <50 bpm, ST >=100 bpm); 1AVB PR >200 ms; complete BBB QRS >=120 ms.
Estimators: identical code/parameters to v1.2 (METRO hr (0,2), pr (5,11), qrs (-10,18.5)); exploratory LPM(emp-err)* reported separately.

PRIMARY method (pre-specified): "PA" = LPM for SB, ST, 1dAVb, RBBB, LBBB and PA-EM(ci) for AF.
PRIMARY comparators: CBPE and CM-ATC (Flühmann et al. 2025); also LS-EM, BBSE, CM-DoC, Source, Rule-ref, Rule-ref(calib).
Primary endpoints: MAE of PPV and of specificity over problems (model x condition with >=15 positives).
Primary test: paired bootstrap (2000) over problems clustered by (source site, condition); success if
P(MAE_PA < MAE_CBPE) >= 0.95 AND P(MAE_PA < MAE_CM-ATC) >= 0.95 for PPV.
Secondary: sensitivity, prevalence MAE; coverage of LPM 95% bootstrap and knowledge-uncertainty intervals (PA-LPM conditions);
results stratified by source site (CODE-15 = same-country/same-guideline; CPSC, ISP = cross-country).
Pre-registered expectation H5: no method achieves sensitivity MAE < 0.10.
Any deviation will be reported as such.
