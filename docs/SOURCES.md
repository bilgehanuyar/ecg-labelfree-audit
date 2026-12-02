# Sources and DOI records (status: R = read full text/relevant sections; A = abstract/summary only; V = metadata verified)

## Closest label-free performance-estimation work
- Flühmann T, Bissoto A, Hoang T-D, Koch LM. Label-free estimation of clinically relevant performance metrics under distribution shifts. arXiv:2507.22776 (2025); in UNSURE 2025 (LNCS, Springer, ISBN 978-3-032-06592-6). [R: methods + datasets sections via arXiv HTML; results on prevalence shift section truncated] — CBPE/ATC/DoC extended to confusion-matrix (CM-ATC, CM-DoC); chest X-ray, binary tasks, 3 datasets; reports degradation under prevalence shift.
- Godau P, et al. Deployment of image analysis algorithms under prevalence shifts. MICCAI 2023, arXiv:2303.12540; journal version "Navigating prevalence shifts in image analysis algorithm deployment" (Medical Image Analysis). [A] — prevalence estimation + recalibration; assumes pure prevalence shift.
- Chen L, Zaharia M, Zou J. Estimating and explaining model performance when both covariates and labels shift. NeurIPS 2022, arXiv:2209.08436. [A] (SEES, sparse joint shift)
- Garg S, et al. Leveraging unlabeled data to predict out-of-distribution performance (ATC). ICLR 2022. [background]
- Guillory D, et al. Predicting with confidence on unseen distributions (DoC). ICCV 2021. [background]
- Saerens M, Latinne P, Decaestecker C. Adjusting the outputs of a classifier to new a priori probabilities. Neural Computation 2002. [background]
- Lipton Z, Wang Y-X, Smola A. Detecting and correcting for label shift with black box predictors (BBSE). ICML 2018. [background]
- Roschewitz M, et al. Automatic correction of performance drift under acquisition shift in medical image classification. Nat Commun 14, 6608 (2023), 10.1038/s41467-023-42396-y. [A]
- Nguyen et al. Reliably detecting model failures in deployment without labels. NeurIPS 2025, arXiv:2506.05047. [A]
- Welinder P, Welling M, Perona P. A lazy man's approach to benchmarking: semisupervised classifier evaluation and recalibration. CVPR 2013. [background]
- Jaffe A, Nadler B, Kluger Y. Estimating the accuracies of multiple classifiers without labeled data. AISTATS 2015, arXiv:1407.7644. [A]
- Kossen J, et al. Active testing: sample-efficient model evaluation. ICML 2021. [background]
- Hui SL, Walter SD. Estimating the error rates of diagnostic tests. Biometrics 1980; Staquet M et al. Methodology for the assessment of new dichotomous diagnostic tests. J Chronic Dis 1981 (imperfect reference correction). [background]
- Measuring diagnostic test performance using imperfect reference tests: a partial identification approach. J Econometrics 2024 (S0304407624001878). [A]

## Data
- Ribeiro AH, et al. Automatic diagnosis of the 12-lead ECG using a deep neural network. Nat Commun 11, 1760 (2020). 10.1038/s41467-020-15432-4 (CODE-test, model architecture style). [V]
- CODE-15%: Zenodo 10.5281/zenodo.4916206. [V]
- CPSC 2018 via CinC 2020: Perez Alday EA, et al. Physiol Meas 2020; PhysioNet 10.13026/f4ab-0814; Zenodo 10.5281/zenodo.6362422 (denoised copy). [V]
- ISP multi-expert ECG dataset: Zenodo 10.5281/zenodo.13335524. [V]

## Clinical definitions
- Samesima N, et al. Diretriz da SBC sobre a Análise e Emissão de Laudos Eletrocardiográficos – 2022. Arq Bras Cardiol 2022;119(4):638–680. 10.36660/abc.20220623 [R: HR limits] — sinus bradycardia <50 bpm, sinus tachycardia ≥100 bpm, normal 50–99 bpm.
- AHA/ACCF/HRS recommendations for standardization and interpretation of the ECG (Surawicz 2009; Rautaharju 2009) — SB <60 bpm, 1AVB PR >200 ms, complete BBB QRS ≥120 ms. [background, to cite]
