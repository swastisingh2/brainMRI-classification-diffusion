# Targeted Diffusion Augmentation and Tumor-Constrained Counterfactuals for Brain Tumor MRI

Swasti Singh, Khoa Ngoc Le, Raymond Wang, Sivaganesh Balaganesh

CNN classifiers reach high accuracy on brain tumor MRI, but the aggregate number hides which tumor types they confuse and what image evidence they use. We study both questions on the Figshare T1 contrast-enhanced dataset (3,064 slices, 233 patients, three classes: meningioma, glioma, pituitary):

1. **Augmentation.** Does diffusion-generated data, aimed at the class and the images the classifier gets wrong, improve on standard augmentation?
2. **Explanation.** If a diffusion model may only edit pixels inside the tumor mask, can it still flip the classifier's prediction? Or does the classifier depend on context outside the tumor?

## Main findings

- **Meningioma is the weak class.** In 5-fold cross-validation, meningioma recall is 84%, against 96–97% for glioma and pituitary. Its errors split almost evenly between the other two classes.
- **Generation strength mattered more than targeting.** At img2img strength 0.5, many synthetic images lost their tumor but kept their label, and every strategy scored below standard augmentation. Removing those images, or lowering the strength to 0.3, recovered performance. Only untargeted generation at 0.3 scored above the baseline (0.946 vs 0.936 macro-F1, p = 0.07). No setting improved meningioma recall.
- **The classifiers use more than the tumor.** Only 3–7% of Grad-CAM energy falls inside the tumor mask. Accuracy drops on sagittal slices (86% vs 97% coronal for EfficientNet-B0). Counterfactual edits limited to the tumor flip the prediction far less often than unconstrained edits.

All numbers are on the validation split, averaged over 5 seeds unless stated otherwise. The 508-slice test split is held out for final evaluation.

## Method

| Stage | What we do |
|---|---|
| Data | Per-image 0.5–99.5 percentile intensity clipping; slices resized to 256 px for classifiers and 512 px for the generator. Patient-grouped train / validation / test split (2,193 / 363 / 508) with the test split locked. Details in [`splits/README.md`](splits/README.md). |
| Baselines | ResNet-18, ImageNet-pretrained. **B0** has no augmentation. **B1** uses standard augmentation: flips, ±15° rotation, small shift and scale, brightness and contrast. 5 seeds each, plus 5-fold cross-validation on the training split for out-of-fold error analysis. |
| Generator | Stable Diffusion 1.5 with a rank-16 LoRA (3.2M trainable parameters), fine-tuned on training slices only. Weights are in [`models/lora_sd15_figshare_r16/`](models/lora_sd15_figshare_r16/). |
| Augmentation | Image-to-image generation: noise a real training slice up to strength *s*, then denoise it with a class prompt. The synthetic slice inherits the source's label. |
| Explanation | Grad-CAM, accuracy by imaging plane, and classifier-guided counterfactuals in unconstrained and tumor-mask-constrained modes, with an independent EfficientNet-B0 ensemble as judge. |

### Augmentation strategies

Each strategy adds the same 1,100 synthetic images to the training split.

| | Strategy | Images (men / gli / pit) | Misclassified sources |
|---|---|---|---:|
| **E1** | Untargeted: equal per class, random sources | 368 / 366 / 366 | 8% |
| **E2** | Class-targeted: in proportion to each class's CV error rate | 774 / 179 / 147 | 13% |
| **E3** | Hard-image: E2's class split, sources weighted by 1 − p(true class) | 774 / 179 / 147 | 65% |

Each strategy was run three ways: at strength 0.5; at 0.5 with a tumor-contrast filter; and at strength 0.3. The filter compares mean intensity inside the tumor mask with an 8-pixel ring around it, and drops a synthetic image if it keeps less than half of its source's contrast.

## Results

### Diffusion augmentation

![Validation macro-F1 for all augmentation settings](docs/figures/augmentation_results.png)

| Setting | Strength 0.5 | 0.5, filtered | Strength 0.3 |
|---|---:|---:|---:|
| E1 untargeted | 0.916 ± 0.012 | 0.932 ± 0.007 | **0.946 ± 0.007** |
| E2 class-targeted | 0.920 ± 0.009 | 0.928 ± 0.011 | 0.934 ± 0.005 |
| E3 hard-image | 0.925 ± 0.007 | 0.933 ± 0.008 | 0.918 ± 0.008 |

Baselines: B0 0.920 ± 0.015, B1 0.936 ± 0.007.

About 30% of the strength-0.5 images failed the contrast filter, glioma most often. Filtering brought E1 and E3 back to about 0.93. That fits the explanation that faded tumors acted as label noise. It is not proof, because filtering also shrinks each set to about 780 images.

E1 at strength 0.3 is the only setting above B1 (Welch's t-test, p = 0.07). It was selected from ten settings on one validation set, so it needs confirmation by cross-validation, and against a control that adds the same number of plain copies of real slices.

**Strength 0.3**: synthetic slices stay close to their source, and the tumor is preserved.

![Source and synthetic pairs at strength 0.3](docs/figures/synthetic_s03.png)

**Strength 0.5**: more of the image is redrawn, and in some slices the tumor fades or changes shape.

![Source and synthetic pairs at strength 0.5](docs/figures/synthetic_s05.png)

### Where the classifier looks

![Grad-CAM on validation slices; cyan outlines the tumor mask](results/gradcam_B1_seed0/gradcam_grid.png)

| Model | Grad-CAM energy inside tumor | Pointing game |
|---|---:|---:|
| B1 ResNet-18 | 3.4% (95% CI 2.3–4.5) | 11.3% |
| B1 EfficientNet-B0, 5 seeds | 7.2% (95% CI 4.5–10.1) | 13.5% |

| Plane | Slices | ResNet-18 | EfficientNet-B0 (5 seeds) |
|---|---:|---:|---:|
| Axial | 116 | 94.8% | 95.7 ± 0.9% |
| Coronal | 123 | 96.8% | 97.4 ± 0.7% |
| Sagittal | 124 | 91.1% | 86.3 ± 0.6% |

These are observational measures. They show where activation falls and where errors cluster; they do not show which pixels cause a prediction.

### Counterfactuals

![Meningioma-to-glioma counterfactuals, unconstrained and constrained to the tumor mask](docs/figures/counterfactuals.png)

Columns: original, unconstrained edit, tumor-constrained edit, pixel difference of the constrained edit, dilated tumor mask.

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

20 validation slices per direction. Unconstrained edits nearly always flip B1 but change anatomy outside the tumor. Edits restricted to the tumor flip it far less often while keeping the rest of the scan intact. Constrained edits involving pituitary rarely convince the independent judge (5% in both directions).

## Reproducing

```bash
pip install -r requirements.txt
```

Download the dataset and check it as described in [`splits/README.md`](splits/README.md). Then:

```bash
# 1. Preprocess once (images + masks): 256 px for classifiers, 512 px for diffusion
python scripts/build_cache.py <DATA_ROOT> cache/cache_256.npz
python scripts/build_cache.py <DATA_ROOT> cache/cache_512.npz --size 512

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
python scripts/counterfactual.py --cache cache/cache_512.npz --ckpt runs/<B1_run>/best.pt \
    --judge_ckpt runs/<EffNet_run>/best.pt --lora_dir models/lora --out results/cf_men_to_gli
```

Strategies for `make_synthetic_plan.py` are `untargeted` (E1), `ca_budget` (E2) and `ca_hard` (E3). Checkpoints are selected on validation macro-F1. Only `scripts/evaluate.py --split test` touches the test split. Each script's `--help` lists its options.

## Repository layout

```
brainmri/    data loading, models, metrics, diffusion and Grad-CAM utilities
scripts/     command-line entry points for every step above
splits/      patient-grouped split CSVs, manifest and orientation labels
models/      fine-tuned LoRA weights for Stable Diffusion 1.5
results/     Grad-CAM, orientation and counterfactual-overlap outputs
docs/        figures used in this README
```

## Data and references

- J. Cheng. *Brain Tumor Dataset*, Figshare 1512427, version 8.
- Trabucco et al. *Effective Data Augmentation with Diffusion Models*, arXiv:2302.07944.
- Hu et al. *LoRA: Low-Rank Adaptation of Large Language Models*, ICLR 2022.
- Selvaraju et al. *Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization*, ICCV 2017.

The dataset is used under its source terms. This repository does not include MRI images, except as figures.
