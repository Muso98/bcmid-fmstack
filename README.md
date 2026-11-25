# Frozen foundation models with simple fusion for paired mammography–ultrasound BI-RADS triage (BCMID)

Code, fold assignments and out-of-fold predictions for the manuscript
*"Frozen Foundation Models with Simple Fusion for Paired Mammography–Ultrasound BI-RADS Triage: Modality Complementarity, Confounding and External Validity"* (submitted).

**Task.** Three management classes from paired MG + US examinations of the public BCMID dataset
(332 cases, 323 women): routine (BI-RADS 1–2), indeterminate (BI-RADS 0, 3), positive (BI-RADS 4–6).

**Main result (internal, patient-grouped nested 5-fold CV × 3 seeds, pooled out-of-fold):**

| Model | Macro AUROC (95% CI) |
|---|---|
| CNN fusion (EfficientNet-B2 MG + ConvNeXt-T US, fine-tuned) | 0.704 (0.649–0.755) |
| Nouman & Haraguchi 2026 (LoRA FMs, reported) | 0.759 |
| Frozen FMs, logistic regression, early fusion | 0.834 (0.786–0.879) |
| **FM-Stack: frozen FMs, class-wise late fusion** | **0.852 (0.809–0.890)** |

Full tables: `results/tables/`. Per-case predictions of every model: `results/oof/`.

## Data

| Dataset | Use | Source |
|---|---|---|
| BCMID v3 | development (internal CV) | https://doi.org/10.5281/zenodo.19402690 |
| KAU-BCMD | external test, MG branch | https://www.kaggle.com/datasets/asmaasaad/king-abdulaziz-university-mammogram-dataset |
| BUS-BRA | external test, US branch | https://doi.org/10.5281/zenodo.8231412 |

No images are redistributed here.

**Patient identity.** Cases sharing the patient number before `y` (leading zeros removed) belong to one patient,
e.g. `1000y16` and `1000y17`. This gives 323 patients; every split is patient-disjoint
(`splits/cases_patients_labels.csv`).

## Repository layout

```
splits/
  cases_patients_labels.csv      case_id, patient_id, BI-RADS, 3-class label
  folds_seed_fold_role.csv       seed (0–2) × outer fold (0–4) × role (train / inner_val / test)
src/features/                    frozen-encoder embedding extraction (run on GPU)
  bcmid_fm.py                    preprocessing (MG polarity, Otsu crop, flip; US padding), Mammo-CLIP + MedSigLIP embeddings
  bcmid_extra.py                 DINOv2-L, BiomedCLIP, MG zoom tiles, US flip-TTA (ablations)
  bcmid_external.py              KAU-BCMD (Mammo-CLIP) and BUS-BRA (MedSigLIP) embeddings
  bcmid_kau_dino.py              KAU-BCMD DINOv2 embeddings
  bcmid_text.py                  BI-RADS-lexicon prompt embeddings (concept-bottleneck ablation)
src/models/
  bcmid_baseline.py              case loading, patient grouping, splits, CNN baselines, MLP fusion head
  base_cache.py                  nested base learners (LR per modality/encoder) + inner OOF for stacking
  stack_combo.py                 FM-Stack meta-learner and encoder combinations
  nested.py                      nested LR early fusion and concept-bottleneck models
  bcmid_xattn.py                 token-level heads (ABMIL, cross-attention) — negative ablation
src/analysis/
  make_final_oof.py              collects all OOF predictions into results/oof
  bcmid_final_stats.py           metrics, cluster-bootstrap CIs, paired tests + Holm, DeLong, subgroups,
                                 missing modality, calibration, decision curves
  kau_ext3.py, bus_ext3.py       external per-modality validation (raw and label-free alignment)
src/figures/                     Figures 1–8 and S1–S4 (bcmid_gradcam.py: Grad-CAM maps, Figure 8)
notebooks/                       Kaggle notebooks used for GPU steps (T4), incl. bcmid_gradcam.ipynb
results/                         OOF predictions and all tables reported in the paper
```

## Reproducing

1. **Embeddings (GPU, Kaggle T4).** Run `notebooks/bcmid_tokens_v3.ipynb` (Mammo-CLIP + MedSigLIP per-image embeddings).
   MedSigLIP is gated on Hugging Face: add your token as the Kaggle secret `HF_TOKEN`.
   Optional ablations: `bcmid_extra_v5.ipynb`, `bcmid_text_v4b.ipynb`; external sets: `bcmid_external.ipynb`, `bcmid_kau_dino.ipynb`.
2. **CNN baselines (GPU).** `notebooks/bcmid_cnn_v3.ipynb` (~4–5 h on a T4).
3. **Classifiers and stacking (CPU).** `src/models/base_cache.py <base>` for `mc`, `sig`, `dino_mg`, …; then `stack_combo.py`, `nested.py`,
   and `bcmid_baseline.py --stage fuse --emb_source fm …` for the MLP heads.
4. **Statistics and figures.** `src/analysis/make_final_oof.py`, `bcmid_final_stats.py`, then the scripts in `src/figures/`.

**Paths.** All intermediate files (embeddings, base-learner caches, OOF predictions, external embeddings) go to a
working directory: `work/` in the repository root by default, or the folder given in the environment variable
`BCMID_WORK`. Sub-folders: `tok` (BCMID embeddings), `cache5` (base-learner caches), `final` (OOF predictions and
statistics), `ext` (external embeddings), `gc/gradcam` (Grad-CAM output). Figures are written to `results/figures/`.

## Evaluation protocol

- Patient-grouped, class-stratified 5-fold cross-validation, repeated with seeds 0, 1, 2; a patient-disjoint inner
  validation split inside each outer training fold is used for all model selection and early stopping.
- Out-of-fold probabilities are averaged over seeds per case; metrics are computed on these pooled predictions.
- 95% CIs: patient-cluster bootstrap (2000 resamples). Paired comparisons: paired bootstrap with Holm correction;
  positive-class AUROCs also with DeLong's test.

## Requirements

See `requirements.txt` (Python ≥ 3.10).

## Citation

[to be added after acceptance]

## License

Code: MIT (see `LICENSE`). Datasets keep their own licences.
