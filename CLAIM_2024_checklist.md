# CLAIM 2024 checklist (Tejani et al., Radiol Artif Intell 2024;6(4):e240300)

Location = section of the manuscript.

| # | Item (short) | Status | Location / note |
|---|---|---|---|
| 1 | AI study, technique named in title/abstract | Yes | Title; Abstract |
| 2 | Structured abstract incl. availability | Yes | Abstract; Data Availability |
| 3 | Clinical background, intended role, prior work | Yes | 1. Introduction |
| 4 | Aims, objectives, hypotheses | Yes | 1. Introduction (three questions, contributions) |
| 5 | Prospective or retrospective | Yes | 3.1 — retrospective analysis of public datasets |
| 6 | Study goal, intended use, prediction target | Yes | 3.1, 3.4 — model development; 3-class BI-RADS management triage |
| 7 | Data sources, match to target population | Yes | 3.1, 3.9 |
| 8 | Inclusion/exclusion criteria | Yes | 3.1 — all 332 BCMID cases; one 0-byte US file excluded |
| 9 | Preprocessing, software versions | Yes | 3.2, 3.11; requirements.txt |
| 10 | Subsets of raw data selected | Yes | 3.1 (all images used); 3.9 (external label mapping) |
| 11 | De-identification | Yes | 3.1 — public, de-identified data; no ethics approval required |
| 12 | Missing data handling | Yes | 3.4 missing modality; no missing labels |
| 13 | Acquisition protocol, equipment | Partly | 3.1 — two MG systems by resolution; manufacturers not reported by BCMID (stated) |
| 14 | Reference standard definition | Partly | 3.1 — BI-RADS distributed with BCMID; assignment process not reported (stated) |
| 15 | Rationale and limitations of reference standard | Yes | 5. Discussion (BI-RADS 0/3 variability; not pathology) |
| 16 | Annotators: number, qualifications | Partly | 3.1 — not reported by BCMID (stated) |
| 17 | Test-set annotation method | Partly | Same as 14 |
| 18 | Inter-/intra-rater variability | Partly | 3.1 not available (stated); Discussion cites Lazarus et al. [4] |
| 19 | Data partitioning and rationale | Yes | 3.6; splits/folds_seed_fold_role.csv |
| 20 | Level of partition separation | Yes | 3.1, 3.6 — patient level (323 patients) |
| 21 | Test sample size and how determined | Yes | 3.1 — all available cases; no a-priori calculation |
| 22 | Model architecture | Yes | 3.3–3.5; Figure 1 |
| 23 | Software, frameworks, versions, hardware | Yes | 3.11 (versions, T4 GPU); requirements.txt |
| 24 | Initialization / pre-trained weights | Yes | 3.3 (Mammo-CLIP, MedSigLIP, DINOv2 checkpoints); 3.5 (ImageNet CNNs) |
| 25 | Training details, hyper-parameters, loss | Yes | 3.4, 3.5 |
| 26 | Final model selection | Yes | 3.4 (nested C selection), 3.6 |
| 27 | Ensemble components and combination | Yes | 3.4 (stacking meta-learner); seed averaging in 3.6 |
| 28 | Metrics, clinical relevance, comparison with published models | Yes | 3.6; Table 1 incl. Nouman & Haraguchi [8]; MDL-IIA-style attention fusion and LoRA-adapted encoders on the same folds (3.5, 4.2) |
| 29 | Uncertainty, significance tests, statistical software | Yes | 3.7; 3.11 |
| 30 | Robustness / sensitivity analysis | Yes | 4.4 (confounder subsets), 4.5 (missing modality), 4.8 (seed variance, ablations); sensitivity analyses without BI-RADS 6, BI-RADS 0 vs 3 and by images per case (4.4); per-seed and per-fold dispersion (4.1) |
| 31 | Explainability / interpretability | Yes | Per-class modality analysis (4.3); Grad-CAM of out-of-fold base learners checked against report locations (4.10, Figure 8); concept scores (4.8); meta-learner weights (4.3, Table S1) |
| 32 | Internal performance, consistency with training | Yes | 4.1; inner-validation vs test reported in logs |
| 33 | External testing or justification | Yes | 3.9, 4.7 (per-modality; paired external data unavailable) |
| 34 | Trial registration | NA | Retrospective study |
| 35 | Numbers included/excluded at each step, flowchart | Yes | 3.1; Figure S4 (data flow) |
| 36 | Demographics per partition, bias sources | Partly | Age range 26–82 only; per-case age not provided (stated, 3.1); acquisition/year bias in 4.4 |
| 37 | Performance across partitions and subgroups | Yes | 4.1, 4.4, 4.7 |
| 38 | Accuracy with CIs, calibration, subgroups, imbalance | Yes | Table 1, 4.6, Figure 5; class-balanced losses (3.4, 3.5); prior-corrected calibration and decision curves (3.6, 4.6) |
| 39 | Analysis of errors, misclassified examples | Yes | Figure 6a confusion matrix; 4.9 accuracy per BI-RADS; Figure S3 misclassified cases with reports |
| 40 | Limitations | Yes | 5. Discussion |
| 41 | Implications for practice, next steps | Yes | 5. Discussion; 6. Conclusions |
| 42 | Full protocol / technical details | Yes | GitHub repository |
| 43 | Access to software, models, data | Yes | Data Availability; GitHub |
| 44 | Funding and independence | Yes | Funding statement (no external funding); Conflicts of Interest |
