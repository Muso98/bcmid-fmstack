# FM-Stack: Frozen Foundation Models for Paired Mammography + Ultrasound BI-RADS Triage

[![Python](https://img.shields.io/badge/python-%E2%89%A53.10-blue)](requirements.txt)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![Dataset: BCMID](https://img.shields.io/badge/data-BCMID%20v3-orange)](https://doi.org/10.5281/zenodo.19402690)
[![CLAIM 2024](https://img.shields.io/badge/reporting-CLAIM%202024-lightgrey)](CLAIM_2024_checklist.md)
[![DOI](https://zenodo.org/badge/github/1477665505.svg)](https://doi.org/10.5281/zenodo.24680668)

Code, patient-level splits and out-of-fold predictions for the manuscript

> **Frozen Foundation-Model Features for Paired Mammography–Ultrasound BI-RADS Categories:
> Modality Complementarity, Shortcuts and External Validity** (under review).

Every number in the paper can be recomputed on a laptop from the files in this repository
([Quick start](#quick-start), ~4 min on CPU). No images are redistributed.

![Pipeline](results/figures/fig1_pipeline.png)

## Highlights

- **Task.** Three-class triage of paired mammography (MG) + ultrasound (US) examinations from the public
  BCMID dataset (332 cases, 323 women): *routine* (BI-RADS 1–2), *indeterminate* (BI-RADS 0, 3) and
  *positive* (BI-RADS 4–6).
- **Method.** Two frozen domain-specific foundation models — **Mammo-CLIP** (MG) and **MedSigLIP** (US) — with a
  logistic regression per modality, combined by a **class-wise stacking meta-learner (FM-Stack)**. No
  fine-tuning; a missing modality falls back to the remaining branch unchanged.
- **Result.** Macro AUROC **0.852** (95% CI 0.810–0.888), positive-class AUROC **0.921** — +0.15 over fine-tuned
  CNN fusion and over end-to-end MDL-IIA-style attention fusion, and +0.06 over the best single modality. Adapting the same two
  encoders with LoRA on the same folds gives 0.749 (−0.103 vs. FM-Stack, Holm-adjusted p = 0.002); LoRA in every
  encoder layer (seeds 0 and 1) gives 0.740, 0.111 below FM-Stack (`notebooks/bcmid_lora_full.ipynb`).
- **Honest reporting.** Late vs. early fusion is *not* significantly different; an acquisition-year confounder,
  external per-modality validation, Grad-CAM shortcut cues and all negative ablations are reported.

## Results

Patient-grouped nested 5-fold CV × 3 seeds; out-of-fold probabilities pooled per case; 95% CIs from a
patient-cluster bootstrap (B = 2000).

| Model | Macro AUROC (95% CI) | Routine | Indeterminate | Positive |
|---|---|---|---|---|
| CNN fusion (EfficientNet-B2 MG + ConvNeXt-T US, fine-tuned) | 0.704 (0.656–0.754) | 0.717 | 0.575 | 0.819 |
| MDL-IIA-style attention fusion (end-to-end, same CNN backbones) | 0.707 (0.658–0.757) | 0.725 | 0.596 | 0.800 |
| LoRA-adapted Mammo-CLIP + MedSigLIP, fusion (same folds) | 0.749 (0.699–0.796) | 0.744 | 0.609 | 0.892 |
| FM-LR · MG only (Mammo-CLIP) | 0.746 (0.697–0.793) | 0.734 | 0.602 | 0.901 |
| FM-LR · US only (MedSigLIP) | 0.789 (0.737–0.838) | 0.791 | 0.781 | 0.797 |
| FM-MLP · MG+US (concat) | 0.830 (0.784–0.873) | 0.817 | 0.768 | 0.905 |
| FM-LR · MG+US (early fusion) | 0.834 (0.786–0.877) | 0.829 | 0.770 | 0.902 |
| **FM-Stack · MG+US (proposed)** | **0.852 (0.810–0.888)** | **0.850** | **0.783** | **0.921** |
| FM-Stack+ · adds DINOv2 MG encoder | 0.862 (0.823–0.897) | 0.861 | 0.777 | 0.947 |

**Paired comparisons (FM-Stack − other, Holm-adjusted):** vs. CNN fusion +0.148 (p = 0.004);
vs. MDL-IIA-style fusion +0.144 (p = 0.004); vs. US only +0.062 (p = 0.004); vs. MG only +0.106 (p = 0.004);
vs. early fusion +0.018 (n.s.). Eight pre-specified comparisons; see `results/tables/table_comparisons.csv`.

**Modality complementarity.** MG is strong for *positive* (0.901) but weak for *indeterminate* (0.602);
US is the reverse (0.781 for indeterminate). Fusion keeps the best of both, and the fitted meta-learner
shows it: the own-class weight is on US for routine/indeterminate (0.67/0.66) and on MG for positive (0.64).

**Missing modality.** FM-Stack falls back to MG only 0.746 / US only 0.789 with no retraining.

**Confounding.** Examination year alone predicts the label with AUROC 0.649. In the homogeneous subset
(scanner A, acquired ≤ 2020, n = 270) FM-Stack reaches 0.797 (0.740–0.848) vs. 0.646 for CNN fusion — the ranking
holds, but FM-Stack is no longer significantly better than US only or early fusion there. When every model is
**retrained** inside this subset (v1.2.0), FM-Stack falls to 0.722 and early fusion reaches 0.737, so the
full-cohort values should be read as an upper bound (see [Revision analyses](#revision-analyses-v120)).

**Image-count cue.** Positive cases were imaged unilaterally (no positive case has four MG images), and image
counts alone reach macro AUROC 0.743. Within the two-MG-image stratum FM-Stack still reaches 0.850, but its
positive-class AUROC drops to 0.882. Without BI-RADS 6 it reaches 0.848.

**Skin markers.** Masking skin-line markers, letters and labels lowers the MG branch from 0.746 to 0.721 but FM-Stack
only from 0.852 to 0.844 (`notebooks/bcmid_markers_skin.ipynb`, `src/analysis/marker_stats.py`).

**Calibration.** Class-balanced training makes raw probabilities assume equal priors; after prior
correction to the cohort prevalence FM-Stack has ECE 0.032 and Brier 0.322. Recalibrate to the local
prevalence before use.

**External validation (per modality).**

| Branch | External set | No adaptation | Label-free alignment | Within-dataset probe |
|---|---|---|---|---|
| MG (Mammo-CLIP) | KAU-BCMD (512 women) | 0.586 | 0.712 | 0.904 |
| US (MedSigLIP) | BUS-BRA (1064 cases) | 0.568 | 0.562 | 0.710 |

<p align="center">
  <img src="results/figures/fig2_overall.png" width="49%">
  <img src="results/figures/fig3_complementarity.png" width="49%">
</p>

**Interpretation, not detection.** Grad-CAM maps of the out-of-fold base models often fall on the reported
lesion, but radiopaque skin and scar markers can also attract the MG model (a possible shortcut).
The models are trained with case-level labels only and do not localise lesions.

![Grad-CAM](results/figures/fig8_gradcam.png)

## Revision analyses (v1.2.0)

Added after an internal review of the manuscript. Code in `src/revision/`, outputs in `results/revision/`.
Every model is retrained inside each subset with the full nested protocol (not re-evaluated on a subset).

| Analysis | Stack | Early fusion | US | MG |
|---|---|---|---|---|
| Full cohort | 0.852 | 0.834 | 0.789 | 0.746 |
| De-confounded subset, retrained (system A, ≤ 2020, n = 270) | 0.722 | 0.737 | 0.711 | 0.618 |
| Without BI-RADS 6, retrained | 0.848 | | | |
| Count-invariant MG and US (mean pooling only) | 0.801 | | | |
| US overlays removed (crop, callipers, text, inpainting) | 0.823 | | 0.742 | |
| US encoder replaced by USFM | 0.818 | | 0.727 | |
| Tuned LoRA-Stack (rank and learning rate chosen on inner validation) | 0.818 | | 0.785 | 0.729 |
| Full-depth LoRA fusion (seeds 0 and 1) | 0.740 | | | |

Other additions are the Nadeau–Bengio corrected repeated-CV t-test, minimum detectable differences,
meta-learner input transforms (log, clr, log-odds), small-batch label-free alignment for the external sets,
keyword parsing of the BCMID reports (indication, density, modality behind BI-RADS 3) and a visual check of all
951 MG crops. All numbers quoted in the paper are in `results/revision/numbers.json`.

**GPU steps (Kaggle T4).**

| Notebook | Output | Used by |
|---|---|---|
| `notebooks/bcmid_us_clean.ipynb` | cleaned US tokens, USFM tokens, overlay statistics | `c_usclean.py`, `c_fov.py` |
| `notebooks/bcmid_lora_grid_A.ipynb`, `bcmid_lora_grid_B.ipynb` | LoRA rank × learning-rate grid | `c_lora.py` |
| `notebooks/bcmid_lora_full_s12.ipynb` (resume: `bcmid_lora_full_s2_resume.ipynb`) | full-depth LoRA, seeds 1 and 2 | `c_lora.py` |
| `notebooks/bcmid_reports.ipynb` | report text, MG preprocessing check | `c_reports.py`, `c_mgcheck.py` |

Seed 2 of full-depth LoRA finished two of five folds within the GPU quota. Its predictions are kept in
`results/oof/per_seed/lora_full_preds.csv` but are not pooled. The pooled `results/oof/lora_full_fusion.csv`
uses seeds 0 and 1.

**Running.** Put the Kaggle result zips in `kaggle_outputs/` (or set `BCMID_KAGGLE`). `BCMID_WORK` must hold
`tok/` and `ext/` from steps 1 and the external notebooks, and `cache5/` from step 3.

```bash
cd src/revision
python r01_repro.py            # reproduces 0.852 and 0.746 with the revision core
python r02_subsets.py          # retraining inside subsets
python r03_stats.py            # Nadeau–Bengio, MDD, seed spread, LoRA-Stack
python r04_subsets_summary.py
python r05_external.py         # small-batch and class-mix alignment
python c_usclean.py; python c_fov.py; python c_lora.py; python c_reports.py; python c_mgcheck.py; python ablations.py
python claims.py               # -> results/revision/numbers.json
```

## Quick start

Recompute every metric, confidence interval, paired test, subgroup, calibration and decision-curve result
from the stored out-of-fold predictions (CPU only, no images needed):

```bash
git clone https://github.com/Muso98/bcmid-fmstack.git
cd bcmid-fmstack
pip install numpy pandas scipy scikit-learn matplotlib

mkdir -p work/final && cp results/oof/*.csv work/final/
python src/analysis/bcmid_final_stats.py          # -> work/final/stats/  (~4 min)
python src/figures/bcmid_figures_v3.py            # -> results/figures/   (Figures 2–6)
python src/analysis/review_analyses.py            # -> results/tables/review/ (sensitivity analyses; needs work/cache5 from step 3)
```

The output tables are identical to `results/tables/`.

## Full reproduction

| Step | Hardware | What to run |
|---|---|---|
| 1. Frozen embeddings | GPU (Kaggle T4) | `notebooks/bcmid_tokens_v3.ipynb` — Mammo-CLIP + MedSigLIP per-image embeddings |
| 2b. LoRA-adapted encoders | GPU, ~7 h | `notebooks/bcmid_lora.ipynb` → `python src/analysis/lora_stats.py` |
| 2. CNN baselines | GPU, ~4–5 h | `notebooks/bcmid_cnn_v3.ipynb`; MDL-IIA-style fusion: `notebooks/bcmid_mdliia.ipynb` (`--fusion iia`) |
| 3. Base learners + FM-Stack | CPU | `src/models/base_cache.py <mc\|sig\|dino_mg>`, then `src/models/stack_combo.py`, `src/models/nested.py` |
| 4. Collect predictions | CPU | `src/analysis/make_final_oof.py` |
| 5. Statistics and figures | CPU | `src/analysis/bcmid_final_stats.py`, scripts in `src/figures/` |
| Optional | GPU | ablations `bcmid_extra_v5.ipynb`, `bcmid_text_v4b.ipynb`; external sets `bcmid_external.ipynb`, `bcmid_kau_dino.ipynb`; Grad-CAM `bcmid_gradcam.ipynb` |

MedSigLIP is gated on Hugging Face: accept its licence and add your token as the Kaggle secret `HF_TOKEN`.

**Paths.** Intermediate files go to `work/` in the repository root, or to the folder given in the environment
variable `BCMID_WORK`: `tok/` (BCMID embeddings), `cache5/` (base-learner caches), `final/` (OOF predictions and
statistics), `ext/` (external embeddings), `gc/gradcam/` (Grad-CAM maps).

## Data

| Dataset | Use | Source |
|---|---|---|
| BCMID v3 | development (internal CV) | https://doi.org/10.5281/zenodo.19402690 |
| KAU-BCMD | external test, MG branch | https://www.kaggle.com/datasets/asmaasaad/king-abdulaziz-university-mammogram-dataset |
| BUS-BRA | external test, US branch | https://doi.org/10.5281/zenodo.8231412 |

**Patient identity.** Cases sharing the patient number before `y` (leading zeros removed) belong to one woman,
e.g. `1000y16` and `1000y17`. This gives 323 patients; every split is patient-disjoint.

## Repository layout

```
splits/
  cases_patients_labels.csv   case_id, patient_id, BI-RADS, 3-class label
  case_meta.csv               case_id, mammography system (scB), acquisition year, post-treatment flag
  folds_seed_fold_role.csv    seed (0–2) × outer fold (0–4) × role (train / inner_val / test)
src/
  features/   frozen-encoder embedding extraction (GPU)
  models/     base learners, FM-Stack meta-learner, early-fusion / MLP / CNN baselines, ablations
  analysis/   OOF collection, statistics (bootstrap, Holm, DeLong), external validation
  revision/   retrained subsets, overlay removal, USFM, LoRA grid, reports (v1.2.0)
  figures/    Figures 1–8 and S1–S4, Grad-CAM
notebooks/    Kaggle notebooks for the GPU steps
results/
  oof/        per-case out-of-fold probabilities of every model
  tables/     all tables reported in the paper
  figures/    all figures
  revision/   numbers.json, report summary, small Kaggle outputs (v1.2.0)
CLAIM_2024_checklist.md       reporting checklist
```

## Evaluation protocol

- Patient-grouped, class-stratified 5-fold cross-validation, repeated with seeds 0, 1, 2.
- A patient-disjoint inner validation split inside each outer training fold is used for all model selection;
  the stacking meta-learner is trained on inner 5-fold out-of-fold predictions only.
- Out-of-fold probabilities are averaged over seeds per case; metrics are computed on these pooled predictions.
- 95% CIs: patient-cluster bootstrap (2000 resamples). Paired comparisons: paired bootstrap with Holm
  correction over eight comparisons; positive-class AUROCs also with DeLong's test.
- Calibration (ECE, Brier), decision-curve analysis, subgroup analysis by scanner and acquisition year.

## Citation

If you use this code, please cite the software release archived on Zenodo (all versions: [10.5281/zenodo.24680668](https://doi.org/10.5281/zenodo.24680668); v1.1.0: [10.5281/zenodo.24814211](https://doi.org/10.5281/zenodo.24814211)) and, once published, the paper:

```bibtex
@software{musaev_fmstack_2026,
  author    = {Musaev, Musabek},
  title     = {FM-Stack: Frozen Foundation Models for Paired Mammography + Ultrasound BI-RADS Triage},
  year      = {2026},
  version   = {1.2.0},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.24814211},
  url       = {https://github.com/Muso98/bcmid-fmstack}
}
```

GitHub's "Cite this repository" button uses [`CITATION.cff`](CITATION.cff). Please also cite the BCMID, KAU-BCMD
and BUS-BRA datasets and the Mammo-CLIP and MedSigLIP models.

## License

Code: MIT (see [LICENSE](LICENSE)). Datasets and pretrained models keep their own licences.

## Contact

Musabek Musaev — Department of Computer Systems, Tashkent University of Information Technologies named after
Muhammad al-Khwarizmi — musabekmusayev98@gmail.com
