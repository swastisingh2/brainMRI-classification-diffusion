# Validation analysis handoff (2026-11-28)

All analyses use the fixed 363-image validation split. The test split was not run.

## Training artifacts from Colab

- `results/summary/summary_val.csv`: B1 ResNet-18 seed 0 macro-F1 0.9312; B1-effnet five-seed macro-F1 0.9206 ± 0.0011.
- The five B1-effnet `best.pt` files are under `checkpoints/B1-effnet_standard_efficientnet_b0_seed*/`.

## Grad-CAM

| Model | Checkpoints | Tumor mask energy share (95% patient bootstrap CI) | Pointing game (95% CI) | Top 10% IoU |
|---|---:|---:|---:|---:|
| B1 ResNet-18 | 1 | 0.0335 (0.0231–0.0446) | 0.1129 (0.0554–0.1807) | 0.0901 |
| B1-effnet | 5, averaged | 0.0716 (0.0450–0.1007) | 0.1350 (0.0632–0.2219) | 0.0930 |

Figures, per-image CSVs, summaries, and maps are in `results/gradcam_B1_seed0/` and `results/gradcam_B1_effnet_5seed/`. The figures show broad activation beyond the tumor masks. These localization measures do not establish which pixels causally drive predictions.

The local CPU checkpoint inference differs from Colab's saved B1 predictions on two images (paths ending `762.mat` and `1299.mat`). The Grad-CAM run reports 0.9366 accuracy, while the saved Colab prediction CSV reports 0.9421. Use the saved Colab evaluation for classifier accuracy; the attribution metrics above come from the local checkpoint runs.

## Slice orientation

`splits/val_orientations.csv` has one visually reviewed label per validation image: 116 axial, 123 coronal, and 124 sagittal. See `splits/val_orientations_provenance.md` for the labeling method and review caveat. Unlike the earlier expectation that pituitary is mostly coronal, the validation subset is fairly balanced across planes within each class.

| Orientation | Images | B1 ResNet-18 accuracy | B1-effnet accuracy, mean ± SD over 5 seeds |
|---|---:|---:|---:|
| Axial | 116 | 0.9483 | 0.9569 ± 0.0086 |
| Coronal | 123 | 0.9675 | 0.9740 ± 0.0068 |
| Sagittal | 124 | 0.9113 | 0.8629 ± 0.0057 |

Full tables and plots are in `results/orientation_B1_seed0/` and `results/orientation_B1_effnet_5seed/`. The lower sagittal accuracy is a useful shortcut check, but the orientation analysis is observational and should not be described as proof of a shortcut.

## Counterfactual overlap

Khoa's ZIP contains eight NPZ files: constrained and unconstrained counterfactuals for four source-to-target class directions. Each file has `images`, `orig_images`, `masks`, `indices`, and `paths`; all images and masks are 512 × 512, all 20 indices per file are unique validation indices, and the paths match the cache. Every image in each file was analyzed (20/20). This is a selected counterfactual subset, not all 363 validation slices. The same 20 meningioma originals appear in both meningioma-to-glioma and meningioma-to-pituitary directions.

Top-10% pixel IoU means use the saved B1 ResNet-18 seed-0 Grad-CAM maps, resized from 256 to 512 pixels to match Khoa's images. CF difference is `|counterfactual − original|`. The summaries provide means and standard deviations, not confidence intervals.

| Direction | Mode | n | Grad-CAM / CF difference | Grad-CAM / tumor mask | CF difference / tumor mask |
|---|---|---:|---:|---:|---:|
| Glioma → meningioma | Constrained | 20 | 0.1286 | 0.1059 | 0.1079 |
| Glioma → meningioma | Unconstrained | 20 | 0.0984 | 0.1059 | 0.0449 |
| Meningioma → glioma | Constrained | 20 | 0.1597 | 0.1006 | 0.0941 |
| Meningioma → glioma | Unconstrained | 20 | 0.1362 | 0.1006 | 0.0477 |
| Meningioma → pituitary | Constrained | 20 | 0.1618 | 0.1006 | 0.0926 |
| Meningioma → pituitary | Unconstrained | 20 | 0.1423 | 0.1006 | 0.0536 |
| Pituitary → meningioma | Constrained | 20 | 0.0693 | 0.0746 | 0.1016 |
| Pituitary → meningioma | Unconstrained | 20 | 0.0504 | 0.0746 | 0.0341 |

For every row, the `iou_summary.csv`, `iou_summary.json`, and `gradcam_cf_mask_grid.png` are under `results/cf_overlap/cf_<direction>_lora_s05/<mode>/`. For example, the first figure is `results/cf_overlap/cf_gli_to_men_lora_s05/constrained/gradcam_cf_mask_grid.png`. The constrained CF differences overlap tumor masks more than the corresponding unconstrained differences in all four directions. This describes these selected images; it does not establish that the differences cause the classifier's decisions.

## Pending team work

Raymond's final frozen test evaluation remains a separate team step after Swasti's written Phase 2 freeze confirmation and checkpoints.
