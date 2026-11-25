# CLAIM 2024 checklist (Tejani et al., Radiol Artif Intell 2024;6(4):e240300)

Location = section of the manuscript. **Gap** = item to complete before submission.

| # | Item (short) | Status | Location / note |
|---|---|---|---|
| 1 | AI study, technique named in title/abstract | Yes | Title; Abstract |
| 2 | Structured abstract incl. availability | Yes | Abstract; Data Availability |
| 3 | Clinical background, intended role, prior work | Yes | 1. Introduction |
| 4 | Aims, objectives, hypotheses | Yes | 1. Introduction (three questions, contributions) |
| 5 | Prospective or retrospective | Yes | 2.1 — retrospective analysis of public datasets |
| 6 | Study goal, intended use, prediction target | Yes | 2.1, 2.4 — model development; 3-class BI-RADS management triage |
| 7 | Data sources, match to target population | Yes | 2.1, 2.9 |
| 8 | Inclusion/exclusion criteria | Yes | 2.1 — all 332 BCMID cases; one 0-byte US file excluded |
| 9 | Preprocessing, software versions | Yes | 2.2, 2.10; requirements.txt |
| 10 | Subsets of raw data selected | Yes | 2.1 (all images used); 2.9 (external label mapping) |
| 11 | De-identification | Yes | 2.1 — public, de-identified data; no ethics approval required |
| 12 | Missing data handling | Yes | 2.4 missing modality; no missing labels |
| 13 | Acquisition protocol, equipment | Partly | 2.1 — two MG systems by resolution; manufacturers not reported by BCMID (stated) |
| 14 | Reference standard definition | Partly | 2.1 — BI-RADS distributed with BCMID; assignment process not reported (stated) |
| 15 | Rationale and limitations of reference standard | Yes | 4. Discussion (BI-RADS 0/3 variability; not pathology) |
| 16 | Annotators: number, qualifications | Partly | 2.1 — not reported by BCMID (stated) |
| 17 | Test-set annotation method | Partly | Same as 14 |
| 18 | Inter-/intra-rater variability | Partly | 2.1 not available (stated); Discussion cites Lazarus et al. [4] |
| 19 | Data partitioning and rationale | Yes | 2.6; splits/folds_seed_fold_role.csv |
| 20 | Level of partition separation | Yes | 2.1, 2.6 — patient level (323 patients) |
| 21 | Test sample size and how determined | Yes | 2.1 — all available cases; no a-priori calculation |
| 22 | Model architecture | Yes | 2.3–2.5; Figure 1 |
| 23 | Software, frameworks, versions, hardware | Yes | 2.10 (versions, T4 GPU); requirements.txt |
| 24 | Initialization / pre-trained weights | Yes | 2.3 (Mammo-CLIP, MedSigLIP, DINOv2 checkpoints); 2.5 (ImageNet CNNs) |
| 25 | Training details, hyper-parameters, loss | Yes | 2.4, 2.5 |
| 26 | Final model selection | Yes | 2.4 (nested C selection), 2.6 |
| 27 | Ensemble components and combination | Yes | 2.4 (stacking meta-learner); seed averaging in 2.6 |
| 28 | Metrics, clinical relevance, comparison with published models | Yes | 2.6; Table 1 incl. Nouman & Haraguchi [8] |
| 29 | Uncertainty, significance tests, statistical software | Yes | 2.7; 2.10 (add scikit-learn/SciPy versions) |
| 30 | Robustness / sensitivity analysis | Yes | 3.4 (confounder subsets), 3.5 (missing modality), 3.8 (seed variance, ablations) |
| 31 | Explainability / interpretability | Partly | Per-class modality analysis (3.3), meta-learner weights (2.4); concept scores (3.8); no saliency maps |
| 32 | Internal performance, consistency with training | Yes | 3.1; inner-validation vs test reported in logs |
| 33 | External testing or justification | Yes | 2.9, 3.7 (per-modality; paired external data unavailable) |
| 34 | Trial registration | NA | Retrospective study |
| 35 | Numbers included/excluded at each step, flowchart | Partly | 2.1; **Gap:** add a small flow diagram (332 cases → 951 MG / 1049 US images; external 512 / 1064) |
| 36 | Demographics per partition, bias sources | Partly | Age range 26–82 only; per-case age not provided (stated, 2.1); acquisition/year bias in 3.4 |
| 37 | Performance across partitions and subgroups | Yes | 3.1, 3.4, 3.7 |
| 38 | Accuracy with CIs, calibration, subgroups, imbalance | Yes | Table 1, 3.6, Figure 5; class-balanced losses (2.4, 2.5) |
| 39 | Analysis of errors, misclassified examples | Partly | Figure 6a confusion matrix; **Gap:** add 2–3 misclassified example cases to Figure S1 |
| 40 | Limitations | Yes | 4. Discussion |
| 41 | Implications for practice, next steps | Yes | 4. Discussion; 5. Conclusions |
| 42 | Full protocol / technical details | Yes | GitHub repository |
| 43 | Access to software, models, data | Yes | Data Availability; GitHub |
| 44 | Funding and independence | **Gap** | Funding statement to complete |
