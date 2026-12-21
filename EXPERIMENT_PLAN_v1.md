# EXPERIMENT_PLAN_v1 — Feature-group ablations (pre-registration DRAFT)

Date drafted: 2026-10-22. Status: **DRAFT. Review, then freeze (SHA256 hash) BEFORE any ablation is run.**
Project: Random Forest, CIC-IDS2017 → CSE-CIC-IDS2018, binary (BENIGN = 0, ATTACK = 1).

## 1. Evidence status that motivates this plan

| Evidence | Status |
|---|---|
| E0 baseline on CIC18: Macro-F1 0.468997, MCC 0.105968, ATTACK recall 0.014899 | Verified from saved artifacts (frozen snapshot `results_frozen_2026-10-22`) |
| Rate/duration/IAT/direction-mean/min/max formulas hold at ~100% in both datasets; Fwd IAT Total uses the same unit as Flow Duration | Verified on early-row samples (label-free) |
| Average Packet Size and Packet Length Mean are computed differently in the two datasets (median ratio to bytes/packets: 1.125 vs 1.000 and 0.934 vs 0.889) | Verified on early-row samples; the cause is NOT established |
| Packet-length statistics are strongly shifted for ATTACK and Average Packet Size has high model importance | Association only |

## 2. Status classes (must be stated in the paper)

- **Primary (E0):** existing frozen run. The only result that may be called an untouched external test.
- **Exploratory (E1–E4):** E3/E4 are motivated by an audit that read CIC18 *feature columns* (no labels). They must be reported as exploratory/post-hoc, never as untouched external tests.
- **Confirmatory (later):** CIC-DDoS2019, after its own schema/label audit. Feature sets below are frozen now and evaluated once.

## 3. Fixed elements (identical for every variant)

- Training data: CIC-IDS2017 only. Balanced reservoir sample, 200,000 BENIGN + 200,000 ATTACK.
- Random Forest: 120 trees, `max_features="sqrt"`, `min_samples_leaf=2`, `class_weight="balanced_subsample"`. No hyperparameter tuning.
- Median imputer fitted on the CIC17 training sample only. Decision threshold fixed at 0.5. No threshold selection using CIC18 labels.
- Evaluation: every valid labelled CIC18 row. Same label rule as E0.
- Seeds: 42, 43, 44 (reservoir sample and forest). E0 seeds 43 and 44 are new runs and define the noise floor.

## 4. Variants

| ID | Feature set | Selection basis |
|---|---|---|
| E0 | All 77 mapped features | Existing frozen run |
| E1 | E0 minus redundant and constant features | **CIC17 training sample only.** Drop the later member of any pair that is exactly equal in 100% of training-sample rows (candidates: RST/ECE, Fwd PSH/SYN, Fwd URG/CWE, Subflow Fwd/Bwd Packets and Bytes vs Total, Avg Fwd/Bwd Segment Size vs Packet Length Mean). Drop features with zero variance in the training sample. Verification happens in code on CIC17 only. |
| E2 | E1 minus Destination Port | Possible dataset-specific shortcut (highest impurity importance) |
| E3 | E1 minus {Average Packet Size, Packet Length Mean, Packet Length Std, Packet Length Variance} | Exploratory; Std and Variance are grouped because they plausibly share the packet-length list (inferred). Max/Min Packet Length are kept because they were verified consistent. |
| E4 | E1 minus Destination Port minus the four packet-length statistics | Combination |

No variant may be added or changed after results are seen without labelling it post-hoc.

## 5. Outcomes

Primary: Macro-F1, MCC, balanced accuracy, ATTACK recall, ATTACK precision, confusion matrix, per-file ATTACK recall.
Diagnostic only: ROC-AUC and PR-AUC (ranking quality independent of the 0.5 threshold). Not used to choose a threshold.

## 6. Decision rules (declared before running)

- Noise floor = range of E0 Macro-F1 and ATTACK recall across seeds 42–44.
- A variant effect is **material** only if its mean change vs E0 exceeds 3× the noise floor AND is at least 0.05 absolute in Macro-F1 or in ATTACK recall.
- A material effect shows that the model's CIC18 behaviour is associated with that feature group. It does **not** show that definitional differences caused the failure.
- If no variant is material, report the negative result: these feature groups alone do not explain the failure.

## 7. Not allowed

Tuning forest hyperparameters; choosing thresholds from CIC18 labels; training on any CIC18 row; reporting E1–E4 as untouched external tests; overwriting any existing result.

## 8. Outputs

New directory `results\ablation_v1\`, one subfolder per variant and seed, each with config JSON, feature list, seed, confusion matrices and metrics. Existing results are never modified.

## 9. Known limitations

The audit used early rows of each file; attack families are pooled and differently composed across datasets; the cause of the packet-length difference (for example CICFlowMeter version or flow construction) is unverified and needs documentation or literature support.
