# EXPERIMENT_PLAN_CIC19_v1: Confirmatory external check on CIC-DDoS2019 (pre-registration DRAFT)

Date drafted: 2026-10-25. Status: **DRAFT. Review, then freeze (SHA256 hash) BEFORE any model score on CIC-DDoS2019 is computed.**
Scope: a small, secondary check. The primary study remains CIC-IDS2017 to CSE-CIC-IDS2018.

## 1. Purpose

Test, once and on data not used for any earlier decision, whether the failure pattern found on CSE-CIC-IDS2018 recurs:
"ranking of attacks above benign traffic survives, but decisions at threshold 0.5 do not."

## 2. Data (from the label-only audit, results\cic_ddos2019_audit_v1)

- Official UNB CSV release, day 03-11 only: LDAP, MSSQL, NetBIOS, Portmap, Syn, UDP, UDPLag (7 files).
- 20,364,525 valid labelled rows: BENIGN 56,965 (0.280 percent), ATTACK 20,307,560. Every file contains BENIGN rows.
- All 77 model features are present under their CIC-IDS2017 names in every file, including Destination Port.
- Labels inside a file do not always match the file name (for example UDPLag.csv holds 606,749 Syn and 112,475 UDP rows and only 1,873 UDPLag rows). Attack family is therefore taken from the Label column, never from the file name.
- Day 01-12 is not used. This choice is fixed now and is not changed after results are seen.

## 3. Fixed elements

- Model: the frozen primary model `results\cross_dataset\rf_cic17_cross_dataset_model.joblib` (E0, seed 42, 77 features, median imputer fitted on CIC-IDS2017). No retraining, no tuning, no feature removal.
- Preprocessing: identical to the CIC18 run (same label rule, BENIGN = 0, every other valid label = 1; header and blank-label rows skipped; non-numeric and infinite values set to missing and imputed with the CIC17 medians). No deduplication. Identifier columns (Flow ID, Source IP, Source Port, Destination IP, Timestamp, Unnamed: 0, Inbound, SimillarHTTP) are never read as features.
- Decision rule: argmax of predicted probabilities (threshold 0.5). No threshold selection with CIC-DDoS2019 labels.
- Every valid labelled row is evaluated once.

## 4. Pre-registered hypotheses

- **H1 (conservative decisions):** BENIGN recall at 0.5 is at least 0.99.
- **H2 (ranking survives, decisions fail):** for at least 4 of the 7 attack labels, ROC-AUC against all 56,965 BENIGN rows is at least 0.90 while ATTACK recall at 0.5 is at most 0.10.
- **H3 (low pooled detection):** pooled ATTACK recall at 0.5 is below 0.50.

Interpretation rule: the CIC18 pattern "recurs" only if H2 holds. H1 and H3 are reported either way. Any result, including a refutation, is reported.

## 5. Descriptive (no hypothesis)

- Per attack label: rows, ATTACK recall at 0.5, ROC-AUC against pooled BENIGN, score quantiles.
- Per file: rows, BENIGN and ATTACK counts, confusion matrix.
- Label-free definition check (no model): median of Average Packet Size divided by (total bytes / total packets). Reference values from the earlier audit: CIC17 1.125, CIC18 1.000.

## 6. Metrics and caveats stated in advance

Reported: confusion matrix, BENIGN recall (specificity), ATTACK recall, balanced accuracy, ROC-AUC, per-label metrics, row counts.
Reported with an explicit caveat: Macro-F1 and MCC. With 99.72 percent ATTACK prevalence they depend strongly on prevalence and are not comparable with CIC18 values.
Not reported as evidence: accuracy and PR-AUC (both are dominated by the attack majority).
BENIGN rows (56,965) are few, so BENIGN recall and ROC-AUC carry more sampling uncertainty than on CIC18.

## 7. Not allowed

Training or tuning on CIC-DDoS2019; choosing thresholds, features or models from its labels; adding day 01-12 after seeing results; describing any later, modified analysis as part of this confirmatory test.

## 8. Outputs

New folder `results\cic_ddos2019_eval_v1\` (never overwritten): overall metrics, confusion matrix, per-file and per-label metrics, saved probabilities, run config with model hash and plan hash, library versions.

## 9. Known limitations

One day only; one model seed; DDoS-only attack families, most without a CIC-IDS2017 counterpart (inferred); few BENIGN rows; feature names match CIC-IDS2017 exactly, but equal definitions are not proven.
