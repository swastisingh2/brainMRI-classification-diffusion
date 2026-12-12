# Targeted Diffusion Augmentation and Tumor-Constrained Counterfactuals for Brain Tumor MRI

Swasti Singh, Khoa Ngoc Le, Raymond Wang, Sivaganesh Balaganesh

Convolutional networks classify brain tumor MRI slices with high overall accuracy. That single number can hide two problems: the model may keep confusing one tumor type with another, and it may base its decisions on parts of the image other than the tumor. This repository studies both problems. We use a diffusion model to generate extra training images aimed at the classifier's mistakes. We then use the same diffusion model to edit tumors and probe what changes the classifier's prediction.

## Contents

- [Background](#background)
- [Research questions](#research-questions)
- [Data](#data)
- [Method](#method)
  - [Baseline classifiers and error analysis](#baseline-classifiers-and-error-analysis)
  - [Diffusion augmentation](#diffusion-augmentation)
  - [Explaining the classifier](#explaining-the-classifier)
- [Reproducing](#reproducing)
- [Repository layout](#repository-layout)
- [Results](#results)
  - [Baselines: which class is hardest](#baselines-which-class-is-hardest)
  - [Diffusion augmentation](#diffusion-augmentation-1)
  - [Final test results](#final-test-results)
  - [Where the classifier looks](#where-the-classifier-looks)
  - [Counterfactuals](#counterfactuals)
  - [Data leakage audit](#data-leakage-audit)
- [Conclusions and limitations](#conclusions-and-limitations)
- [References](#references)

## Background

**The task.** Each input is one 2D slice from a contrast-enhanced T1-weighted MRI scan. The model must say which of three tumor types it shows:

- **Meningioma** grows from the membranes that surround the brain.
- **Glioma** grows from glial cells inside the brain tissue.
- **Pituitary tumors** grow in the pituitary gland at the base of the skull.

The three types are treated differently, so telling them apart matters. They can look alike on a single slice, especially when the tumor is small or sits near the edge of the brain.

**Data augmentation** means training on modified copies of the training images so the model sees more variety. Standard augmentation uses simple transforms: flips, small rotations, brightness changes. These transforms cannot create new tumor appearances.

**Diffusion models** are generative models trained to remove noise from images. To produce a new image, they start from noise and denoise it step by step, guided by a text prompt. In *image-to-image* mode, the starting point is a real image with only part of the noise added. The result is a new image that stays close to the original. A *strength* parameter between 0 and 1 controls how much of the original is redrawn.

**Counterfactual explanations** test whether an edit to an input changes the model's prediction. Comparing tumor-only edits with unrestricted edits helps probe whether information outside the tumor contributes to a prediction. A successful or failed edit alone does not establish which pixels caused the original decision.

## Research questions

1. **Augmentation.** Standard augmentation does not help every class equally. Does diffusion-generated data, aimed at the class and the specific images the classifier gets wrong, help more?
2. **Explanation.** When a diffusion model may only edit pixels inside the tumor mask, can it still flip the classifier's prediction? Or does the classifier depend on anatomy outside the tumor?

## Data

We use the Figshare brain tumor dataset (Cheng et al., version 8): 3,064 slices from 233 patients. Every slice has a tumor mask outlining the tumor.

| Split | Slices | Meningioma / Glioma / Pituitary |
|---|---:|---|
| Train | 2,193 | 537 / 1,010 / 646 |
| Validation | 363 | 66 / 153 / 144 |
| Test | 508 | 105 / 263 / 140 |

The split is by patient, not by slice. Neighbouring slices from one scan are nearly identical, so a slice-level split would let the model see near-copies of its test images during training. Validation is used for every model choice. The test split is held out for the final evaluation.

Each slice's intensities are clipped to its 0.5–99.5 percentile range. Slices are resized to 256 px for classifiers and 512 px for the diffusion model. Download steps, checksums and the split procedure are in [`splits/README.md`](splits/README.md).

## Method

### Baseline classifiers and error analysis

We train an ImageNet-pretrained ResNet-18 in two settings, each with 5 random seeds:

- **B0** uses no augmentation.
- **B1** uses standard augmentation: horizontal flip, ±15° rotation, small shift and scale, brightness and contrast.

We also train a 5-seed EfficientNet-B0 baseline (**B1-effnet**) with the same standard augmentation as an independent architecture check. Models are compared by **macro-F1**, the average of per-class F1 scores. It gives each tumor type equal weight even though glioma has twice as many slices as meningioma.

To find which errors to target, we run 5-fold cross-validation of B1 on the training split. We keep the *out-of-fold* predictions, so every training slice is scored by a model that never trained on it. These predictions give a per-class error rate and a per-image probability of being wrong, which decide how synthetic images are allocated.

### Diffusion augmentation

**Generator.** Stable Diffusion 1.5, fine-tuned on training slices only with a rank-16 LoRA adapter. LoRA trains a small set of added weights (3.2M parameters) and leaves the original model frozen. The prompt is "a contrast-enhanced T1-weighted brain MRI slice showing a {class} tumor". Weights are in [`models/lora_sd15_figshare_r16/`](models/lora_sd15_figshare_r16/).

**Generation.** Each synthetic image is made in image-to-image mode from one real training slice. The image keeps that slice's label.

**Strategies.** Every strategy adds the same 1,100 synthetic images, so any difference comes from *which* images are generated, not how many.

| | Strategy | Images (men / gli / pit) | Sources the model misclassified |
|---|---|---|---:|
| **E1** | Untargeted: equal per class, random source slices | 368 / 366 / 366 | 8% |
| **E2** | Class-targeted: in proportion to each class's CV error rate | 774 / 179 / 147 | 13% |
| **E3** | Hard-image: E2's class split, with sources weighted by 1 − p(true class) | 774 / 179 / 147 | 65% |

**Settings.** Each strategy is run three ways:

- at strength 0.5;
- at strength 0.5 with a tumor-contrast filter;
- at strength 0.3.

The filter measures how visible the tumor is: the difference in mean intensity inside the tumor mask and in an 8-pixel ring around it. A synthetic image is dropped if it keeps less than half of its source's contrast. The point is to remove images whose tumor faded during generation but which still carry a tumor label.

### Explaining the classifier

- **Grad-CAM** estimates which image regions contribute to the predicted-class logit. We measure how much of the resulting heatmap falls inside the tumor mask. For five-seed EfficientNet results, each checkpoint's map targets its own predicted class before the maps are averaged; if checkpoints disagree, the average combines different class targets.
- **Imaging plane.** Each validation slice is labelled axial, coronal or sagittal, and we compare accuracy across planes.
- **Counterfactuals.** Starting from a validation slice, the LoRA diffusion model regenerates it toward a target class, and B1's gradients steer each step toward flipping B1's prediction. There are two modes. *Unconstrained* may change any pixel. *Tumor-constrained* may only change pixels inside a slightly enlarged tumor mask; the rest of the scan is reset to the original at every step. An independent EfficientNet-B0 ensemble checks whether a flip also fools a second model. FID measures how realistic the edited images are.

## Reproducing

```bash
pip install -r requirements.txt
```

Download and check the dataset as described in [`splits/README.md`](splits/README.md). Then:

```bash
# 1. Preprocess once (images + masks) and run the perceptual-hash duplicate audit
python scripts/build_cache.py <DATA_ROOT> cache/cache_256.npz
python scripts/build_cache.py <DATA_ROOT> cache/cache_512.npz --size 512
python scripts/audit_duplicates.py --cache cache/cache_256.npz --out_dir results/audit

# 2. Baselines and cross-validation (seeds 0-4; add --fold 0..4 for CV)
python scripts/train_classifier.py --cache cache/cache_256.npz --out_root runs --results_root results \
    --exp B1 --aug standard --seed 0
python scripts/summarize_runs.py results

# 3. LoRA generator (training split only)
python scripts/train_diffusion_lora.py --cache cache/cache_512.npz --out_dir models/lora

# 4. Plan, generate, filter, and train with synthetic data
python scripts/make_synthetic_plan.py --oof_csv <oof.csv> --strategy untargeted --budget 1100 --out plan.csv
python scripts/generate_synthetic.py --plan plan.csv --lora_dir models/lora --cache cache/cache_512.npz \
    --out synthetic/E1_s03.npz --strength 0.3
python scripts/filter_synthetic.py --synthetic synthetic/E1_s03.npz --cache cache/cache_256.npz --out synthetic/E1_s03_filt
python scripts/train_classifier.py --cache cache/cache_256.npz --out_root runs --results_root results \
    --exp E1s03 --aug standard --synthetic synthetic/E1_s03.npz --seed 0

# 5. Explanations
python scripts/gradcam.py --cache cache/cache_256.npz --ckpts runs/<B1_run>/best.pt --out results/gradcam_B1
python scripts/orientation_eval.py --orientations splits/val_orientations.csv \
    --preds results/<B1_run>/predictions_val.csv --out results/orientation_B1
python scripts/counterfactual.py --cache cache/cache_512.npz --ckpt runs/<B1_run>/best.pt \
    --judge_ckpt runs/<EffNet_run>/best.pt --lora_dir models/lora --out results/cf_men_to_gli

# 6. Final test evaluation
python scripts/evaluate.py --cache cache/cache_256.npz --ckpt runs/<run_name>/best.pt --split test \
    --out results/final_test/<run_name>
python scripts/compare_gradcam_cf.py --cf_npz results/cf_men_to_gli/counterfactuals_constrained.npz \
    --gradcam_npz results/gradcam_B1/gradcam_maps.npz --out results/cf_overlap_men_to_gli
```

The strategies for `make_synthetic_plan.py` are `untargeted` (E1), `ca_budget` (E2) and `ca_hard` (E3). Checkpoints are selected on validation macro-F1. The Grad-CAM and counterfactual-overlap commands require local checkpoints and generated arrays; only selected summaries and figures are committed. The final test evaluation uses `scripts/evaluate.py --split test` after model selection is frozen. Each script's `--help` lists its options.

## Repository layout

```
brainmri/    data loading, models, metrics, diffusion and Grad-CAM utilities
scripts/     command-line entry points for every step above
splits/      patient-grouped split CSVs, manifest and orientation labels
models/      fine-tuned LoRA weights for Stable Diffusion 1.5
results/     Grad-CAM, orientation, audit, test and counterfactual outputs
docs/        figures used in this README
```

## Results

Unless stated otherwise, classifier metrics below use the validation split and are reported as mean ± standard deviation over five seeds. The cross-validation confusion matrix instead pools out-of-fold predictions from the training split; the Grad-CAM ResNet-18 result uses one seed, and counterfactual results use selected validation slices.

### Baselines: which class is hardest

| | Macro-F1 | Meningioma recall | Glioma recall | Pituitary recall |
|---|---:|---:|---:|---:|
| B0, no augmentation | 0.920 ± 0.015 | 0.927 | 0.898 | 0.971 |
| B1, standard augmentation | 0.936 ± 0.007 | 0.927 | 0.942 | 0.954 |

Standard augmentation raises macro-F1, but almost all of the gain is in glioma. Meningioma recall does not change.

Cross-validation on the training split shows the same weakness more clearly. Rows are the true class, columns the predicted class, pooled over the 5 folds:

| True \ Predicted | Meningioma | Glioma | Pituitary | Recall |
|---|---:|---:|---:|---:|
| Meningioma (537) | **450** | 45 | 42 | 83.8% |
| Glioma (1,010) | 32 | **972** | 6 | 96.2% |
| Pituitary (646) | 15 | 5 | **626** | 96.9% |

Meningioma is misclassified four to five times as often as the other classes, and its errors split evenly between glioma and pituitary. Glioma and pituitary are rarely confused with each other. This is why the targeted strategies E2 and E3 give most of their budget to meningioma.

### Diffusion augmentation

![Validation macro-F1 for all augmentation settings](docs/figures/augmentation_results.png)

| Setting | Strength 0.5 | 0.5, filtered | Strength 0.3 |
|---|---:|---:|---:|
| E1 untargeted | 0.916 ± 0.012 | 0.932 ± 0.007 | **0.946 ± 0.007** |
| E2 class-targeted | 0.920 ± 0.009 | 0.928 ± 0.011 | 0.934 ± 0.005 |
| E3 hard-image | 0.925 ± 0.007 | 0.933 ± 0.008 | 0.918 ± 0.008 |

For comparison, B1 scores 0.936 ± 0.007.

**At strength 0.5, every strategy scored below B1.** Meningioma recall also fell, to 0.87–0.89, despite 774 extra meningioma images in E2 and E3. About 30% of these synthetic images failed the contrast filter, glioma most often. Filtering brought E1 and E3 back to about 0.93. That fits the explanation that faded tumors acted as label noise. It is not proof, because filtering also shrinks each set to about 780 images.

**At strength 0.3, untargeted E1 is the only setting above B1** (0.946 vs 0.936, Welch's t-test p = 0.07). Targeting made results worse at this strength: E3 scored lowest of the three. No setting improved meningioma recall over B1.

**Strength 0.3**: the synthetic slice stays close to its source, and the tumor is preserved.

![Source and synthetic pairs at strength 0.3](docs/figures/synthetic_s03.png)

**Strength 0.5**: more of the image is redrawn, and in some slices the tumor fades or changes shape.

![Source and synthetic pairs at strength 0.5](docs/figures/synthetic_s05.png)

### Final test results

Once all settings were fixed on validation, we evaluated each baseline and augmentation model once on the held-out test split (508 slices, 31 patients; mean ± SD over 5 seeds):

| Setting | Macro-F1 | ΔB1 | Accuracy | Meningioma recall | Glioma recall | Pituitary recall |
|---|---:|---:|---:|---:|---:|---:|
| B0, no augmentation | 0.891 ± 0.017 | -4.7 | 0.910 | 0.798 | 0.954 | 0.911 |
| B1, standard augmentation | 0.938 ± 0.006 | — | 0.946 | **0.952** | 0.935 | **0.961** |
| B1-effnet (EfficientNet-B0) | 0.919 ± 0.011 | -1.9 | 0.927 | 0.949 | 0.907 | 0.949 |
| E1 (strength 0.5) | 0.927 ± 0.011 | -1.1 | 0.936 | 0.935 | 0.922 | 0.961 |
| E2 (strength 0.5, class-targeted) | 0.919 ± 0.019 | -1.9 | 0.928 | 0.931 | 0.910 | 0.960 |
| E3 (strength 0.5, hard-image) | 0.914 ± 0.020 | -2.4 | 0.924 | 0.920 | 0.916 | 0.943 |
| E1f (0.5, filtered) | **0.938 ± 0.010** | **+0.1** | **0.948** | 0.916 | **0.962** | 0.947 |
| E2f (0.5, filtered) | 0.935 ± 0.009 | -0.3 | 0.944 | 0.943 | 0.935 | 0.961 |
| E3f (0.5, filtered) | 0.913 ± 0.007 | -2.5 | 0.924 | 0.911 | 0.916 | 0.949 |
| E1s03 (strength 0.3) | 0.936 ± 0.008 | -0.2 | 0.945 | 0.939 | 0.942 | 0.954 |
| E2s03 (strength 0.3) | 0.921 ± 0.023 | -1.7 | 0.932 | 0.922 | 0.931 | 0.940 |
| E3s03 (strength 0.3) | 0.902 ± 0.036 | -3.6 | 0.912 | 0.939 | 0.885 | 0.941 |

On unseen patients, B1 scores 4.7 macro-F1 points above B0 (0.938 vs 0.891) and lifts meningioma recall from 0.798 to 0.952. E1s03's +0.9-point validation edge over B1 did not transfer to test (0.936 vs 0.938), while contrast-filtered E1f tied B1 (0.938). Confusion-aware targeting (E2, E3) lowered test scores across all three generation settings.

### Where the classifier looks

![Grad-CAM on validation slices; cyan outlines the tumor mask](results/gradcam_B1_seed0/gradcam_grid.png)

| Model | Grad-CAM energy inside tumor (95% CI) | Pointing game (95% CI) | Top-10% IoU |
|---|---:|---:|---:|
| B1 ResNet-18, seed 0 | 3.35% (2.31–4.46) | 11.29% (5.54–18.07) | 0.0901 |
| B1 EfficientNet-B0, 5 seeds | 7.16% (4.50–10.07) | 13.50% (6.32–22.19) | 0.0930 |

Only a small share of Grad-CAM's signal falls inside the annotated tumor. The pointing game counts how often the single strongest point lies inside the tumor, and that happens in only 11–14% of slices. These are localization measures, not proof that the tumor is ignored or that non-tumor pixels causally determine the prediction. Tumor masks can cover a small fraction of the image, so a mask-area baseline would help interpret the percentages.

| Plane | Slices | ResNet-18 | EfficientNet-B0 (5 seeds) |
|---|---:|---:|---:|
| Axial | 116 | 94.8% | 95.7 ± 0.9% |
| Coronal | 123 | 96.8% | 97.4 ± 0.7% |
| Sagittal | 124 | 91.1% | 86.3 ± 0.6% |

Both models are least accurate on sagittal slices; EfficientNet-B0 drops 11.1 percentage points from coronal to sagittal. All three classes occur in every plane, but their distributions are not identical: 44% of meningioma validation slices are sagittal. Plane labels were assigned by visual review rather than scanner metadata, and this observational comparison does not prove why the gap occurs.

### Counterfactuals

![Meningioma-to-glioma counterfactuals, unconstrained and constrained to the tumor mask](docs/figures/counterfactuals.png)

The columns are: original, unconstrained edit, tumor-constrained edit, pixel difference of the constrained edit, and dilated tumor mask.

| Direction | Mode | B1 flip rate | Judge flip rate | FID ↓ |
|---|---|---:|---:|---:|
| Men → Gli | Unconstrained | 100% | 100% | 149.4 |
| Men → Gli | Constrained | 60% | 30% | 32.5 |
| Gli → Men | Unconstrained | 100% | 95% | 148.7 |
| Gli → Men | Constrained | 45% | 40% | 29.9 |
| Men → Pit | Unconstrained | 85% | 15% | 151.0 |
| Men → Pit | Constrained | 15% | 5% | 33.8 |
| Pit → Men | Unconstrained | 100% | 65% | 162.5 |
| Pit → Men | Constrained | 30% | 5% | 44.8 |

Each direction uses 20 validation slices. Unconstrained edits nearly always flip B1, but they also change the skull, orbits and healthy tissue. Edits restricted to the tumor flip B1 in only 15–60% of cases, while keeping the scan far more realistic (FID 30–45 vs 149–163). Constrained edits involving pituitary rarely convince the independent judge (5% in both directions).

### Data leakage audit

We computed 64-bit `pHash` and `dHash` fingerprints on the preprocessed 256 px grayscale slices to audit both Figshare v8 and the 4-class Kaggle brain tumor dataset:

- **Figshare splits.** Out of all 4,692,516 slice pairs, 4,933 had Hamming distance `d_pHash <= 8` (4,017 within the same split and patient; 916 across splits). Under a stricter near-duplicate cutoff (`d_pHash <= 4` and `d_dHash <= 6`), only 4 pairs flagged across splits (< 0.0001% of all pairs), confirming that patient-grouped splitting prevented cross-split leakage.
- **Kaggle external dataset.** After removing `no_tumor` images and deduplicating at `d_pHash <= 6`, 1,985 of the 5,400 tumor images (36.8%) matched Figshare slices and 1,165 (21.6%) were internal duplicates across Kaggle folders, leaving 2,250 unique images (708 meningioma, 961 glioma, 581 pituitary). Because Kaggle lacks patient IDs for grouped confidence intervals and includes the Sartaj subset (which has known label errors between meningioma and glioma), we excluded it from test evaluation.

## Conclusions and limitations

- **Image fidelity mattered more than targeting.** Diffusion augmentation hurt when the generated images lost their tumor. Once the tumors were preserved, it was roughly on par with standard augmentation. Aiming the images at the weakest class or the hardest slices did not improve meningioma recall.
- **Validation gains did not transfer to test.** E1 at strength 0.3 was 0.9 points ahead of B1 on validation (p = 0.07), but finished 0.2 points behind B1 on the held-out test set (0.936 vs. 0.938), while contrast-filtered E1f tied B1 (0.938). None of the diffusion augmentation settings improved on standard augmentation on unseen patients.
- **The classifiers may rely on surrounding context.** Low Grad-CAM overlap with the tumor, weaker accuracy on sagittal slices, and low flip rates for tumor-only edits motivate that concern. These measures do not establish which pixels cause a prediction.
- **Single-dataset evaluation.** A perceptual-hash audit across all 4,692,516 Figshare pairs found only 4 cross-split matches (< 0.0001%, across distinct patient IDs). Because the external Kaggle dataset had heavy Figshare overlap (36.8%), internal repeats (21.6%), missing patient IDs, and known label noise in its Sartaj subset, final test evaluation is limited to the 31 held-out patients in Figshare v8.

## References

- J. Cheng. *Brain Tumor Dataset*. Figshare, article 1512427, version 8.
- B. Trabucco et al. *Effective Data Augmentation with Diffusion Models*. arXiv:2302.07944.
- E. Hu et al. *LoRA: Low-Rank Adaptation of Large Language Models*. ICLR 2022.
- R. Selvaraju et al. *Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization*. ICCV 2017.

The dataset is used under its source terms. This repository contains no MRI images, apart from the figures.