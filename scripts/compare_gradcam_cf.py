"""Compute top-10% pixel IoU between Grad-CAM maps, counterfactual difference maps, and tumor masks.

Bridges Person 2 (Grad-CAM) and Person 1 (scripts/counterfactual.py). Accepts one or more
counterfactuals_<mode>.npz files produced by scripts/counterfactual.py and either:
  --gradcam_npz   precomputed gradcam_maps.npz from scripts/gradcam.py, OR
  --ckpts         one or more classifier best.pt checkpoints to compute predicted-class
                  Grad-CAM directly on the counterfactuals' orig_images (e.g. 512px).

Outputs in --out:
    iou_per_image.csv          per-image IoUs, energy shares inside mask, and Spearman correlation
    iou_summary.csv            mean +/- std per counterfactual mode
    iou_summary.json           full summary metadata
    gradcam_cf_mask_grid.png   visual comparison: Orig | Mask | Grad-CAM | |CF-Orig| | Top-10% Overlap

Example:
    python scripts/compare_gradcam_cf.py \
        --cf_npz results/cf_men_to_gli/counterfactuals_unconstrained.npz \
                 results/cf_men_to_gli/counterfactuals_constrained.npz \
        --ckpts checkpoints/B1_*/best.pt \
        --out results/gradcam_cf_iou
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from brainmri.gradcam import (  # noqa: E402
    binary_iou,
    compute_gradcam_batch,
    dilate_binary_mask,
    load_checkpoint_model,
    mask_energy_share,
    preprocess_uint8_batch,
    target_layer_for,
    top_fraction_mask,
)
from brainmri.plots import SURFACE, INK  # noqa: E402
from brainmri.utils import pick_device  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cf_npz", type=Path, nargs="+", required=True, help="counterfactuals_<mode>.npz file(s)")
    p.add_argument("--gradcam_npz", type=Path, default=None, help="precomputed gradcam_maps.npz")
    p.add_argument("--ckpts", type=Path, nargs="*", default=[], help="classifier best.pt checkpoint(s)")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--top_frac", type=float, default=0.10, help="top pixel share for IoU (default 0.10 = 10%%)")
    p.add_argument("--dilate_px", type=int, default=0, help="optional tumor mask dilation")
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--n_grid", type=int, default=6, help="examples per CF mode in the comparison grid")
    p.add_argument("--min_gpu_gb", type=float, default=0.0)
    return p.parse_args()


def infer_mode_name(path: Path) -> str:
    stem = path.stem
    return stem[len("counterfactuals_"):] if stem.startswith("counterfactuals_") else stem


def load_or_compute_gradcams(
    paths: np.ndarray,
    orig_images: np.ndarray,
    gradcam_npz: Path | None,
    ckpts: list[Path],
    batch_size: int,
    device: torch.device,
) -> np.ndarray:
    """Return Grad-CAM maps (N, H, W) float32 matching `orig_images`."""
    n, h, w = orig_images.shape
    if gradcam_npz is not None:
        g = np.load(gradcam_npz, allow_pickle=False)
        saved_paths = g["paths"].astype(str)
        pos = {str(pth): i for i, pth in enumerate(saved_paths)}
        if len(pos) != len(saved_paths):
            raise ValueError(f"{gradcam_npz} contains duplicate image paths; map alignment is ambiguous")
        missing = [str(p) for p in paths if str(p) not in pos]
        if missing:
            raise RuntimeError(f"{gradcam_npz} is missing {len(missing)} counterfactual paths, e.g. {missing[:3]}")
        sel = [pos[str(p)] for p in paths]
        cams = g["cams"][sel].astype(np.float32)
        if cams.shape[-2:] != (h, w):
            t = torch.from_numpy(cams).unsqueeze(1)
            cams = F.interpolate(t, size=(h, w), mode="bilinear", align_corners=False)[:, 0].numpy()
        return cams

    all_cams = []
    for ckpt in ckpts:
        model, cfg = load_checkpoint_model(ckpt, device)
        img_size = int(cfg.get("img_size", 224))
        layer = target_layer_for(model, cfg["model"])
        chunks = []
        for s in range(0, n, batch_size):
            xb = preprocess_uint8_batch(orig_images[s:s + batch_size], img_size, device)
            cb, _ = compute_gradcam_batch(model, layer, xb, out_size=h, target_classes=None)
            chunks.append(cb)
        all_cams.append(np.concatenate(chunks, axis=0))

    ens = np.mean(np.stack(all_cams, axis=0), axis=0)
    cmax = ens.reshape(n, -1).max(axis=1).reshape(-1, 1, 1)
    return np.where(cmax > 1e-8, ens / np.maximum(cmax, 1e-8), 0.0).astype(np.float32)


def build_overlap_rgb(cam_top: np.ndarray, diff_top: np.ndarray, mask_bin: np.ndarray) -> np.ndarray:
    """RGB visualisation of top-10% masks: R=CF diff, G=Tumor mask, B=Grad-CAM."""
    rgb = np.zeros((*cam_top.shape, 3), dtype=np.float32)
    rgb[..., 0] = diff_top.astype(np.float32)
    rgb[..., 1] = mask_bin.astype(np.float32)
    rgb[..., 2] = cam_top.astype(np.float32)
    return rgb


def save_grid(records: list[dict], out_path: Path, top_frac: float):
    """Save visual comparison: Orig | Mask | Grad-CAM | |CF-Orig| | Top-10% Overlap."""
    if not records:
        return
    rows = len(records)
    fig, axes = plt.subplots(rows, 5, figsize=(13.5, 2.7 * rows), facecolor=SURFACE)
    if rows == 1:
        axes = axes[None, :]

    pct_label = int(round(top_frac * 100))
    for r, rec in enumerate(records):
        panels = [
            (rec["orig"], "gray", f"{rec['mode']}\n{Path(rec['path']).name}", (0, 255)),
            (rec["mask"].astype(float), "gray", "Tumor Mask", (0, 1)),
            (rec["cam"], "inferno", f"Grad-CAM\nIoU(mask)={rec['iou_cam_mask']:.2f}", (0, 1)),
            (rec["diff"], "inferno", f"|CF - Orig|\nIoU(mask)={rec['iou_cf_mask']:.2f}", (0, max(0.1, float(rec["diff"].max())))),
            (rec["overlap_rgb"], None, f"Top-{pct_label}% Overlap\nIoU(CAM,CF)={rec['iou_cam_cf']:.2f}", None),
        ]
        for c, (img, cmap, title, clim) in enumerate(panels):
            ax = axes[r, c]
            if clim is None:
                ax.imshow(img)
            else:
                ax.imshow(img, cmap=cmap, vmin=clim[0], vmax=clim[1])
            ax.set_title(title, fontsize=8.5, color=INK)
            ax.axis("off")

    fig.suptitle(
        f"Grad-CAM vs Counterfactual Diff vs Mask (Overlap RGB: Red=CF top-{pct_label}%, Green=Mask, Blue=Grad-CAM)",
        fontsize=10.5,
        color=INK,
        y=0.995,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=140, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)


def main():
    a = parse_args()
    if (a.gradcam_npz is None) == (not a.ckpts):
        raise SystemExit("Provide exactly one Grad-CAM source: --gradcam_npz or --ckpts.")

    device = pick_device(a.min_gpu_gb)
    a.out.mkdir(parents=True, exist_ok=True)

    per_rows = []
    summary_rows = []
    grid_records = []

    for cf_path in a.cf_npz:
        mode = infer_mode_name(cf_path)
        z = np.load(cf_path, allow_pickle=False)
        cf_imgs = z["images"]
        orig_imgs = z["orig_images"]
        masks = z["masks"]
        paths = z["paths"].astype(str)
        indices = z["indices"]

        cams = load_or_compute_gradcams(paths, orig_imgs, a.gradcam_npz, a.ckpts, a.batch_size, device)

        mode_rows = []
        for k in range(len(cf_imgs)):
            orig_f = orig_imgs[k].astype(np.float32) / 255.0
            cf_f = cf_imgs[k].astype(np.float32) / 255.0
            diff = np.abs(cf_f - orig_f)
            mask_bin = dilate_binary_mask(masks[k], a.dilate_px)

            cam_top = top_fraction_mask(cams[k], a.top_frac)
            diff_top = top_fraction_mask(diff, a.top_frac)

            iou_cam_cf = binary_iou(cam_top, diff_top)
            iou_cam_mask = binary_iou(cam_top, mask_bin)
            iou_cf_mask = binary_iou(diff_top, mask_bin)
            cam_share = mask_energy_share(cams[k], mask_bin)
            cf_share = mask_energy_share(diff, mask_bin)
            rho = spearmanr(cams[k].ravel(), diff.ravel()).statistic
            rho = 0.0 if np.isnan(rho) else float(rho)

            row = {
                "mode": mode,
                "cache_idx": int(indices[k]),
                "path": str(paths[k]),
                "iou_gradcam_cf": round(iou_cam_cf, 5),
                "iou_gradcam_mask": round(iou_cam_mask, 5),
                "iou_cf_mask": round(iou_cf_mask, 5),
                "gradcam_mask_share": round(cam_share, 5),
                "cf_diff_mask_share": round(cf_share, 5),
                "spearman_gradcam_cf": round(rho, 5),
            }
            mode_rows.append(row)
            per_rows.append(row)

            if len([r for r in grid_records if r["mode"] == mode]) < a.n_grid:
                grid_records.append(
                    {
                        "mode": mode,
                        "path": str(paths[k]),
                        "orig": orig_imgs[k],
                        "mask": mask_bin,
                        "cam": cams[k],
                        "diff": diff,
                        "overlap_rgb": build_overlap_rgb(cam_top, diff_top, mask_bin),
                        "iou_cam_cf": iou_cam_cf,
                        "iou_cam_mask": iou_cam_mask,
                        "iou_cf_mask": iou_cf_mask,
                    }
                )

        n = len(mode_rows)
        srow = {"mode": mode, "n": n}
        for col in ("iou_gradcam_cf", "iou_gradcam_mask", "iou_cf_mask", "gradcam_mask_share",
                    "cf_diff_mask_share", "spearman_gradcam_cf"):
            vals = np.array([r[col] for r in mode_rows], dtype=np.float64)
            srow[f"{col}_mean"] = round(float(vals.mean()), 4)
            srow[f"{col}_std"] = round(float(vals.std(ddof=1)) if n > 1 else 0.0, 4)
        summary_rows.append(srow)
        print(f"[{mode}] n={n} | IoU(CAM,CF)={srow['iou_gradcam_cf_mean']:.4f} | "
              f"IoU(CAM,mask)={srow['iou_gradcam_mask_mean']:.4f} | IoU(CF,mask)={srow['iou_cf_mask_mean']:.4f}")

    with open(a.out / "iou_per_image.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(per_rows[0]))
        w.writeheader()
        w.writerows(per_rows)

    with open(a.out / "iou_summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0]))
        w.writeheader()
        w.writerows(summary_rows)

    (a.out / "iou_summary.json").write_text(
        json.dumps({"top_frac": a.top_frac, "dilate_px": a.dilate_px, "summary": summary_rows}, indent=2)
    )
    save_grid(grid_records, a.out / "gradcam_cf_mask_grid.png", a.top_frac)
    print(f"Saved IoU results and grid to {a.out}")


if __name__ == "__main__":
    main()
