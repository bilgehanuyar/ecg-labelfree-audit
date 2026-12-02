# Data audit (verified by download + opening files, 2026-10-26)

| Site | Source / DOI | Licence | Country / setting | fs, length | Labels used | Access verified |
|---|---|---|---|---|---|---|
| CODE-15% (parts 0–2 of 17) | Zenodo 10.5281/zenodo.4916206 (Ribeiro et al., Nat Commun 2020; Lima et al., Nat Commun 2021) | CC-BY-4.0 | Brazil, Telehealth Network of Minas Gerais, 2010–2016, primary care | 400 Hz, 7/10 s (zero padded to 4096) | 6 labels (1dAVb, RBBB, LBBB, SB, AF, ST) from the semi-automatic CODE annotation (automatic + cardiologist text report) — noisy | yes |
| CODE-test | Zenodo 10.5281/zenodo.3765780 | CC-BY-4.0 | Brazil (same network), 827 patients | 400 Hz | gold standard by 2 cardiologists (+ 3rd on disagreement); also 4 human reader groups + DNN | yes |
| CPSC-2018 (CinC 2020 copy, "denoised") | Zenodo 10.5281/zenodo.6362422 (from PhysioNet/CinC 2020 10.13026/f4ab-0814) | CC-BY-4.0 | China, 11 hospitals | 500 Hz, 6–60 s; band-filtered by depositor | SNOMED Dx: AF, IAVB, RBBB (includes incomplete RBBB — see below), LBBB; no SB/ST | yes |
| ISP multi-expert | Zenodo 10.5281/zenodo.13335524 (Avetisyan et al.) | CC-BY-NC-4.0 (non-commercial; OK for academic research) | (Armenia/Russia, ISP RAS group) 5 device IDs | 500 Hz, 10 s | SCP codes, majority of up to 7 cardiologists (unified_decision); 1527 records with expert lead-II P/QRS/T fiducials | yes |
| PTB-XL (Zenodo 7006692 processed copy) | Zenodo 10.5281/zenodo.7006692 | CC-BY-4.0 | Germany | 100 Hz only | ONLY superclass labels, record IDs removed -> **unusable** (would need ptbxl_database.csv from physionet.org, blocked) | partially |

physionet.org and figshare (PTB-XL, Georgia, Chapman, Ningbo, SPH) were not reachable from the compute environment; these datasets were therefore not used.

## Counts after harmonisation (data_proc/, results/data_summary.csv)
| site | records | patients | AF | 1dAVb | RBBB | LBBB | SB | ST |
|---|---|---|---|---|---|---|---|---|
| CODE-15 (p0–2) | 59 757 | 54 820 | 1229 (2.1%) | 1009 (1.7%) | 1639 (2.7%) | 1011 (1.7%) | 979 (1.6%) | 1301 (2.2%) |
| CODE-test | 827 | 827 | 13 (1.6%) | 28 (3.4%) | 34 (4.1%) | 30 (3.6%) | 16 (1.9%) | 37 (4.5%) |
| CPSC | 6 877 | 6 877* | 1221 (17.8%) | 722 (10.5%) | 1857 (27.0%) | 236 (3.4%) | n/a | n/a |
| ISP | 2 732 | 2 732* | 206 (7.5%) | 119 (4.4%) | 86 (3.1%) | 54 (2.0%) | 209 (7.7%) | 101 (3.7%) |
*no patient identifiers available (record-level).

## Leakage / duplicates
- Exact-duplicate recordings (hash of central 6 s): CPSC 250 groups with different record IDs and identical labels; CODE-15 ~144 hashes (partly across patient IDs). No cross-site duplicates. -> splits use duplicate-aware split groups (src/dedup.py).
- Train/val split is patient (split-group) level; targets are entire other sites.
- ISP: one record per ID, patient repeats cannot be ruled out (only matters when ISP is the source).

## Label-definition differences discovered (important for the science)
- Sinus bradycardia: CODE uses <50 bpm (positives' measured HR IQR 46.7–49.0 bpm in CODE-test; rule HR<50 has PPV 0.88 vs 0.14 for HR<60), ISP uses <60 bpm. Consistent with the Brazilian SBC ECG reporting guideline (to be cited after verification) vs AHA/ESC.
- CPSC "RBBB" includes incomplete RBBB (positives' QRSd median 115 ms vs 130–139 ms at ISP/CODE).
These are real, documented deployment hazards; they are used as natural "label-definition shift" cases.

## Sufficiency for the claimed contribution
- 4 sites / 3 countries, 6 conditions, prevalence ranging 1.6–27%: adequate for a development + confirmatory evaluation, but only 4 sites -> conclusions about site-level generalisation are limited; PTB-XL/Georgia/Chapman access would add independent sites.
- Rare positives at CODE-test (13–37) make target "truth" itself noisy (e.g., SE of sensitivity ≈ 0.07–0.12): reported alongside errors.
