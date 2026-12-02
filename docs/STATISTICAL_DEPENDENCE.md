# Dependence structure and what each uncertainty analysis does (and does not) cover

Units in the PNTD evaluation: 1 target site; 9 371 records from 8 529 patients; 3 source sites x 3 seeds = 9 models;
6 conditions measured on the SAME records (multi-label) -> 48 (model, condition) "problems".

| Analysis | Resampling unit | Captures | Ignores / weakness |
|---|---|---|---|
| analyze.py (earlier summaries) | (target, condition) clusters | between-condition variability | with one target only 5–6 clusters; seeds/models treated as exchangeable; target sampling ignored |
| primary_analysis.py (pre-registered) | (source site, condition): 16 clusters | correlation among seeds of the same source | conditions share the same patients (not independent); target sampling noise ignored; P-values optimistic |
| patient_bootstrap.py (v2.1) | PNTD patients (8 529), same resample for all 48 problems | target sampling + cross-model/cross-condition correlation induced by shared records; truth re-estimated | source-model randomness only through 3 fixed seeds; says nothing about other target sites |
| site_pair_analysis.py | source->target site pair (9 pairs) | the most conservative unit for "does it generalise to another hospital" | pairs share sites (not fully independent); includes development and previously inspected pairs; small n |

Conclusion: patient-level intervals are narrow, so the finite PNTD sample is not the main source of uncertainty.
Claims about generalisation must rest on the site-pair level (n = 9, partly dependent), and the PNTD result after
the v2.1 fix is a corrected re-analysis of an inspected test.
