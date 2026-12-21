# Ranked Well, Detected Rarely: Cross-Dataset Audit of Random Forest Intrusion Detection

Code, frozen analysis plans, diagnostic audits, figures, and summary results for the study:

> **Ranked Well, Detected Rarely: A Per-Label Audit of Random Forest Transfer from CIC-IDS2017 to CSE-CIC-IDS2018 and CIC-DDoS2019**  
> Almas Farhan Arnob (Nanjing University of Information Science and Technology, China) and MD. Anwar Parvez (Rangpur Government College, Bangladesh)

## Key Findings

- **In-dataset vs. file-held-out evaluation (CIC-IDS2017):** Binary benign-versus-attack Random Forest Macro-F1 fell from **0.998** under a random split to **0.386** when two capture files were held out; removing exact train-test duplicates changed Macro-F1 by less than 0.001.
- **External transfer to CSE-CIC-IDS2018 (16,232,943 published flows):** Accuracy was **0.833** (vs. **0.831** for an all-benign baseline), with **1.49%** attack recall (**Macro-F1 0.469**, **MCC 0.106**).
- **Ranking vs. thresholding:** Six attack labels were ranked strongly (ROC-AUC $\ge$ 0.90) yet scored below the fixed 0.5 threshold, accounting for **56.9%** of missed attacks. Bot, Infiltration, and DDoS HOIC were ranked weakly and accounted for **41.9%** of missed attacks.
- **Feature-group ablations (E0–E4):** Under a checksum-frozen plan (`EXPERIMENT_PLAN_v1.md`), dropping constant/duplicated features, Destination Port, or four packet-length statistics changed Macro-F1 and attack recall by less than **0.01**.
- **Label-free feature & label-noise audits:** Nominally shared packet-size statistics follow different arithmetic across the three CIC releases, and per-label recall declined with previously reported label corruption (Spearman's $\rho = -0.58$ across 13 labels).
- **Confirmatory test on CIC-DDoS2019:** Under a checksum-frozen plan (`EXPERIMENT_PLAN_CIC19_v1.md`), the frozen model detected **0.0066%** of attack flows, supporting two of three pre-specified hypotheses.

## Repository Structure

| Path | Description |
|---|---|
| `src/` | Core preprocessing, data-quality audits, duplicate/conflict checks, baseline training, and cross-dataset evaluation scripts. |
| `ablation_build_cache.py`, `ablation_run.py` | Feature-group ablation pipeline (variants E0–E4, seeds 42–44). |
| `audit_cic_ddos2019.py`, `cic19_confirmatory_eval.py` | Schema/label audit and frozen confirmatory evaluation on CIC-DDoS2019. |
| `diagnose_cross_dataset.py`, `score_shift_analysis.py` | Per-label ranking/thresholding and score-distribution diagnostics. |
| `validate_feature_mapping.py`, `semantic_consistency_check*.py`, `packet_size_formula_check.py` | Label-free schema, semantic consistency, and packet-size formula audits across datasets. |
| `reconstruct_training_composition.py`, `finalize_cross_dataset_results.py` | Training-sample composition reconstruction and summary aggregation. |
| `make_methods_figures*.py`, `make_results_figures_v2.py` | Scripts generating methods and results figures (PNG/PDF). |
| `EXPERIMENT_PLAN_v1.md` | Feature-group ablation plan (frozen 2026-10-22; SHA-256 `ACACF79CA9A1AB98180AEB970C1D854FDD845E0CBB117E52B3A7A1C9DAA89F69`). |
| `EXPERIMENT_PLAN_CIC19_v1.md` | CIC-DDoS2019 confirmatory plan (frozen 2026-10-25; SHA-256 `FD0A308F0DE04DD94923A6159C0863816BD20FC626D415CDA2B27403DE53668F`). |
| `results/` | Summary CSV/JSON metrics, confusion matrices, audit tables, and generated figures (no raw network flows or binary caches). |
| `results_frozen_2026-10-22/` | Frozen pre-ablation snapshot with SHA-256 manifest. |
| `supplementary_v1/` | Packaged supplementary tables (`S1–S3`), dataset SHA-256 manifest, and frozen plans. |
| `requirements.txt` | Pinned Python package versions used for the experiments. |

## Datasets (Not Included)

Raw CSV files from **CIC-IDS2017**, **CSE-CIC-IDS2018**, and **CIC-DDoS2019** are not redistributed here. Download them from the [Canadian Institute for Cybersecurity (University of New Brunswick)](https://www.unb.ca/cic/datasets/) and verify file integrity against `supplementary_v1/Supplementary_File_S1_dataset_SHA256.csv` or `results/data_manifest_v1/DATA_SHA256_MANIFEST.csv`.

## Environment Setup

Experiments were run on Windows with **Python 3.13.7**, **scikit-learn 1.9.1**, **pandas 3.0.6**, and **NumPy 2.5.4**.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## License

- **Code:** MIT License (see `LICENSE`).
- **Supplementary documents and tables:** CC BY 4.0.
