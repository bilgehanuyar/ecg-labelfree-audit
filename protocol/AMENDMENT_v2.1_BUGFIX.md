# Amendment v2.1 — bug fix to the PNTD final test (2026-10-27, after the v2 results had been inspected)

Status: correction of an implementation error found by an independent review of the delivered ZIP.
This is NOT a new independent test: PNTD results (results/v09_final_pntd) had already been inspected before the fix.

## Bug
PROTOCOL_v2_FROZEN.md specifies the Brazilian SBC 2022 guideline for PNTD (sinus bradycardia < 50 bpm).
src/evaluate.py GUIDE['SB'] had keys code15, codetest, default=60 but no 'pntd' -> the code used 60 bpm for PNTD.
Affected: SB problems on PNTD (6 models: CODE-15 s0-2, ISP s0-2; CPSC models have no SB label) for the estimators that
use guide(c, target): LPM (therefore the PA composite), Rule-ref(calib). Not affected: CBPE, CM-ATC, CM-DoC, LS-EM, BBSE,
Source, Mix-z, PA-EM*, Joint-prev, Rule-ref (naive fixed rule HR<60 & regular RR, by v1 definition), LPM(src-def),
LPM(emp-err)* (pr/qrs only). Dev/confirmatory targets (code15, codetest, isp, cpsc) were already mapped correctly.

## Fix
GUIDE['SB']['pntd'] = 50. Nothing else changed (models, scores, thresholds, METRO, eps, problems, labels).
The as-run pre-fix evaluator is archived as protocol/evaluate_v2_as_run_pre_fix.py.
Re-run: results/v10_pntd_v2.1_bugfix (old results/v09_final_pntd kept unchanged).

## Full protocol-vs-code audit (other items checked)
- ST threshold: protocol "ST >= 100 bpm" (SBC); code uses u > 100 on a 1-bpm grid / rule HR > 100 -> boundary difference only at exactly 100 bpm; left unchanged (frozen), noted.
- METRO hr (0,2), pr (5,11), qrs (-10,18.5): match v1.2.  eps = 0.05: match.  min positives 15: match.  max-F1 source-val threshold: match.
- 1dAVb 200 ms, BBB 120 ms + morphology: match.  Naive Rule-ref uses fixed HR<60 for SB at every site: this is its frozen v1 definition
  (a guideline-agnostic control), not a bug; Rule-ref(calib) is the guideline-aware control.
- --max_target 15000 subsampling was added after v1 freeze; it only affects CODE-15 as a TARGET (development runs); PNTD (9 371) unaffected.
- PNTD label rules: no missed variants found for the 6 labels ("primeiro grau", "BAV 1", unaccented "fibrilacao", "incompleto" variants: 0 occurrences;
  58 flutter records are not counted as AF, consistent with other sites). Labels unchanged.
- Primary analysis clustering (source site x condition) matches v2; earlier analyze.py output clustered by (target, condition) — secondary only.
