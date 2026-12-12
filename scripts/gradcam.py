"""Compute Grad-CAM maps and tumor-localization metrics for trained classifier checkpoints.

Supports one or multiple checkpoints (e.g., all 5 B1 seeds). When multiple checkpoints are given,
per-image heatmaps and predicted probabilities are averaged across seeds, and both ensemble and
per-checkpoint summary stats (with patient-group bootstrap 95% CIs) are saved. In predicted-class
mode, each checkpoint uses its own prediction as the Grad-CAM target before averaging; disagreeing
checkpoints can therefore contribute maps for different classes.

Outputs in --out:
    gradcam_per_image.csv    per-slice localization metrics & predictions
    gradcam_summary.csv      overall, per-class, correct/incorrect, and per-checkpoint stats
    gradcam_summary.json     full metrics + patient-group bootstrap 95% CIs
    gradcam_maps.npz         averaged Grad-CAM maps (N,H,W) float16 + masks/labels/paths
    gradcam_grid.png         visual grid across classes (original + mask contour + Grad-CAM)
    gradcam_errors_grid.png  misclassified examples (if any)
    config.json              run metadata

Examples:
    # Single B1 checkpoint on validation
    python scripts/gradcam.py --cache cache/cache_256.npz --ckpts runs/B1_seed0/best.pt --out results/gradcam_B1

    # All 5 B1 seeds averaged on validation
    python scripts/gradcam.py --cache cache/cache_256.npz --ckpts checkpoints/B1_*/best.pt --out results/gradcam_B1_5seed
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from brainmri import CLASS_NAMES, SPLIT_VERSION  # noqa: E402
from brainmri.data import Cache, MRIDataset, make_transform  # noqa: E402
from brainmri.gradcam import (  # noqa: E402
    binary_iou,
    compute_gradcam_batch,
    dilate_binary_mask,
    load_checkpoint_model,
    mask_energy_share,
    pointing_game_hit,
    target_layer_for,
    top_fraction_mask,
)
from brainmri.plots import SURFACE, INK, INK2  # noqa: E402
from brainmri.utils import code_version, device_name, pick_device, seed_everything  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cache", type=Path, required=True, help="preprocessed .npz cache (e.g. cache_256.npz)")
    p.add_argument("--ckpts", type=Path, nargs="+", required=True, help="one or more best.pt checkpoints")
    p.add_argument("--out", type=Path, required=True, help="output directory")
    p.add_argument("--split", choices=["val", "train", "test"], default="val")
    p.add_argument("--allow_test", action="store_true", help="required to evaluate on --split test")
    p.add_argument("--target_mode", choices=["predicted", "true"], default="predicted",
                   help="differentiate each checkpoint's predicted class or the ground-truth class logit")
    p.add_argument("--dilate_px", type=int, default=0, help="optional tumor mask dilation (pixels at cache size)")
    p.add_argument("--top_frac", type=float, default=0.10, help="top pixel share for IoU with tumor mask")
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--n_grid", type=int, default=4, help="examples per class in gradcam_grid.png")
    p.add_argument("--n_boot", type=int, default=1000, help="patient-group bootstrap resamples")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--min_gpu_gb", type=float, default=0.0)
    return p.parse_args()


def group_bootstrap_means(values: dict[str, np.ndarray], groups: np.ndarray, n_boot: int, seed: int) -> dict:
    """Patient-group bootstrap 95% CIs for a dict of 1D metric arrays."""
    if n_boot <= 0 or len(groups) == 0:
        return {}
    rng = np.random.default_rng(seed)
    uniq = np.unique(groups)
    members = {g: np.flatnonzero(groups == g) for g in uniq}
    boots = {k: [] for k in values}
    for _ in range(n_boot):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([members[g] for g in pick])
        for k, arr in values.items():
            boots[k].append(float(np.mean(arr[idx])))
    return {
        k: [round(float(np.percentile(v, 2.5)), 4), round(float(np.percentile(v, 97.5)), 4)]
        for k, v in boots.items()
    }


def summarize_subset(
    name: str,
    sel: np.ndarray,
    correct: np.ndarray,
    mask_shares: np.ndarray,
    pg_hits: np.ndarray,
    ious: np.ndarray,
    groups: np.ndarray,
    n_boot: int,
    seed: int,
) -> dict:
    """Compute summary row + optional bootstrap CIs for a boolean mask `sel`."""
    n = int(sel.sum())
    if n == 0:
        return {"group": name, "n": 0}
    ms, pg, io = mask_shares[sel], pg_hits[sel], ious[sel]
    ci = group_bootstrap_means(
        {"mask_share": ms, "pointing_game": pg, "iou_top10_mask": io},
        groups[sel],
        n_boot,
        seed,
    )
    return {
        "group": name,
        "n": n,
        "accuracy": round(float(correct[sel].mean()), 4),
        "mask_share_mean": round(float(ms.mean()), 4),
        "mask_share_std": round(float(ms.std(ddof=1)) if n > 1 else 0.0, 4),
        "mask_share_ci95_lo": ci.get("mask_share", ["", ""])[0],
        "mask_share_ci95_hi": ci.get("mask_share", ["", ""])[1],
        "pointing_game_mean": round(float(pg.mean()), 4),
        "pointing_game_ci95_lo": ci.get("pointing_game", ["", ""])[0],
        "pointing_game_ci95_hi": ci.get("pointing_game", ["", ""])[1],
        "iou_top10_mask_mean": round(float(io.mean()), 4),
        "iou_top10_mask_std": round(float(io.std(ddof=1)) if n > 1 else 0.0, 4),
    }


def eval_checkpoint(ckpt_path: Path, cache: Cache, idx: np.ndarray, target_mode: str, batch_size: int, device: torch.device):
    """Run one checkpoint over `idx`, returning (cams, probs, run_label)."""
    model, cfg = load_checkpoint_model(ckpt_path, device)
    img_size = int(cfg.get("img_size", 224))
    out_size = int(cache.images.shape[-1])
    layer = target_layer_for(model, cfg["model"])

    ds = MRIDataset(cache, idx, make_transform("none", img_size))
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)

    cams, probs = [], []
    for x, y_cpu, _ in dl:
        x = x.to(device)
        t_cls = y_cpu.to(device) if target_mode == "true" else None
        cam_b, prob_b = compute_gradcam_batch(model, layer, x, out_size=out_size, target_classes=t_cls)
        cams.append(cam_b)
        probs.append(prob_b)
    run_label = cfg.get("run_name", ckpt_path.parent.name)
    return np.concatenate(cams, axis=0), np.concatenate(probs, axis=0), run_label, cfg


def compute_localization_arrays(cams: np.ndarray, masks: np.ndarray, top_frac: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute per-image mask_share, pointing_game, and top-k IoU arrays."""
    n = len(cams)
    shares = np.zeros(n, dtype=np.float32)
    hits = np.zeros(n, dtype=np.float32)
    ious = np.zeros(n, dtype=np.float32)
    for i in range(n):
        shares[i] = mask_energy_share(cams[i], masks[i])
        hits[i] = pointing_game_hit(cams[i], masks[i])
        ious[i] = binary_iou(top_fraction_mask(cams[i], top_frac), masks[i] > 0)
    return shares, hits, ious


def save_gradcam_grid(
    images: np.ndarray,
    masks: np.ndarray,
    cams: np.ndarray,
    labels: np.ndarray,
    preds: np.ndarray,
    shares: np.ndarray,
    hits: np.ndarray,
    chosen: list[int],
    out_path: Path,
    title: str,
    cols: int = 4,
):
    """Plot selected examples: MRI with cyan tumor outline + inferno Grad-CAM overlay + peak cross."""
    if not chosen:
        return
    rows = int(np.ceil(len(chosen) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.0 * cols, 3.1 * rows), facecolor=SURFACE)
    axes = np.atleast_2d(axes)
    for ax in axes.ravel():
        ax.axis("off")

    for k, pos in enumerate(chosen):
        ax = axes[k // cols, k % cols]
        ax.imshow(images[pos], cmap="gray", vmin=0, vmax=255)
        ax.imshow(cams[pos], cmap="inferno", alpha=0.48, vmin=0.0, vmax=1.0)
        if masks[pos].any():
            ax.contour(masks[pos].astype(float), levels=[0.5], colors=["#00e5ff"], linewidths=1.2)
        if cams[pos].max() > 1e-12:
            py, px = np.unravel_index(int(np.argmax(cams[pos])), cams[pos].shape)
            ax.scatter([px], [py], marker="x", s=45, color="#39ff14", linewidths=1.6)
        t_name, p_name = CLASS_NAMES[int(labels[pos])], CLASS_NAMES[int(preds[pos])]
        status = "ok" if labels[pos] == preds[pos] else "ERR"
        ax.set_title(
            f"T:{t_name[:4]} P:{p_name[:4]} ({status})\nshare={shares[pos]:.2f} PG={int(hits[pos])}",
            fontsize=8.5,
            color=INK,
        )
    fig.suptitle(f"{title}  (cyan=tumor mask, green x=CAM peak)", fontsize=10.5, color=INK, y=0.995)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)


def main():
    a = parse_args()
    if a.split == "test" and not a.allow_test:
        raise SystemExit("Refusing --split test without --allow_test (test split is reserved for final frozen evaluation).")

    seed_everything(a.seed)
    device = pick_device(a.min_gpu_gb)
    cache = Cache(a.cache)
    idx = cache.indices(a.split)
    if len(idx) == 0:
        raise RuntimeError(f"No samples found for split '{a.split}' in {a.cache}")

    masks = np.stack([dilate_binary_mask(cache.masks[i], a.dilate_px) for i in idx])
    labels = cache.labels[idx]
    groups = cache.groups[idx]

    all_cams, all_probs, ckpt_records = [], [], []
    for ckpt in a.ckpts:
        cams_c, probs_c, run_label, cfg = eval_checkpoint(ckpt, cache, idx, a.target_mode, a.batch_size, device)
        preds_c = probs_c.argmax(axis=1)
        sh_c, pg_c, io_c = compute_localization_arrays(cams_c, masks, a.top_frac)
        all_cams.append(cams_c)
        all_probs.append(probs_c)
        ckpt_records.append(
            {
                "run_label": run_label,
                "ckpt": str(ckpt),
                "model": cfg["model"],
                "seed": cfg["seed"],
                "accuracy": round(float((preds_c == labels).mean()), 4),
                "correct": preds_c == labels,
                "mask_share": sh_c,
                "pointing_game": pg_c,
                "iou_top10_mask": io_c,
            }
        )
        print(f"Loaded {run_label} ({cfg['model']} seed {cfg['seed']}): "
              f"acc={(preds_c == labels).mean():.4f} | mask_share={sh_c.mean():.3f} | PG={pg_c.mean():.3f}")

    # Average heatmaps across seeds and re-normalise each ensemble map to [0, 1].
    ens_cams = np.mean(np.stack(all_cams, axis=0), axis=0)
    cmax = ens_cams.reshape(len(idx), -1).max(axis=1).reshape(-1, 1, 1)
    ens_cams = np.where(cmax > 1e-8, ens_cams / np.maximum(cmax, 1e-8), 0.0).astype(np.float32)
    ens_probs = np.mean(np.stack(all_probs, axis=0), axis=0)
    ens_preds = ens_probs.argmax(axis=1)
    correct = ens_preds == labels
    shares, hits, ious = compute_localization_arrays(ens_cams, masks, a.top_frac)

    a.out.mkdir(parents=True, exist_ok=True)

    # ---- Per-image CSV
    per_rows = []
    for k, j in enumerate(idx):
        row = {
            "cache_idx": int(j),
            "relative_path": str(cache.paths[j]),
            "patient_id": str(cache.patient_ids[j]),
            "split_group": str(cache.groups[j]),
            "label": int(labels[k]),
            "class_name": CLASS_NAMES[int(labels[k])],
            "pred": int(ens_preds[k]),
            "pred_name": CLASS_NAMES[int(ens_preds[k])],
            "correct": int(correct[k]),
            "prob_true": round(float(ens_probs[k, labels[k]]), 5),
            "mask_share": round(float(shares[k]), 5),
            "pointing_game": int(hits[k]),
            "iou_top10_mask": round(float(ious[k]), 5),
        }
        if len(ckpt_records) > 1:
            for c_idx, rec in enumerate(ckpt_records):
                row[f"mask_share_ckpt{c_idx}"] = round(float(rec["mask_share"][k]), 5)
                row[f"pg_ckpt{c_idx}"] = int(rec["pointing_game"][k])
        per_rows.append(row)

    with open(a.out / "gradcam_per_image.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(per_rows[0]))
        w.writeheader()
        w.writerows(per_rows)

    # ---- Summary CSV & JSON
    summary_rows = [
        summarize_subset("overall", np.ones(len(idx), dtype=bool), correct, shares, hits, ious, groups, a.n_boot, a.seed)
    ]
    for c_idx, cname in enumerate(CLASS_NAMES):
        summary_rows.append(
            summarize_subset(f"class:{cname}", labels == c_idx, correct, shares, hits, ious, groups, a.n_boot, a.seed)
        )
    summary_rows.append(summarize_subset("correct", correct, correct, shares, hits, ious, groups, a.n_boot, a.seed))
    summary_rows.append(summarize_subset("incorrect", ~correct, correct, shares, hits, ious, groups, a.n_boot, a.seed))

    if len(ckpt_records) > 1:
        for rec in ckpt_records:
            summary_rows.append(
                summarize_subset(
                    f"ckpt:{rec['run_label']}",
                    np.ones(len(idx), dtype=bool),
                    rec["correct"],
                    rec["mask_share"],
                    rec["pointing_game"],
                    rec["iou_top10_mask"],
                    groups,
                    a.n_boot,
                    a.seed,
                )
            )

    fieldnames = list(summary_rows[0])
    with open(a.out / "gradcam_summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, restval="")
        w.writeheader()
        w.writerows([r for r in summary_rows if r["n"] > 0])

    (a.out / "gradcam_summary.json").write_text(
        json.dumps(
            {
                "split": a.split,
                "target_mode": a.target_mode,
                "dilate_px": a.dilate_px,
                "top_frac": a.top_frac,
                "n_ckpts": len(ckpt_records),
                "summary": summary_rows,
            },
            indent=2,
        )
    )

    # ---- Save maps (.npz) for downstream IoU with counterfactuals
    np.savez_compressed(
        a.out / "gradcam_maps.npz",
        cams=ens_cams.astype(np.float16),
        masks=masks.astype(np.uint8),
        labels=labels.astype(np.int64),
        preds=ens_preds.astype(np.int64),
        probs=ens_probs.astype(np.float32),
        indices=idx.astype(np.int64),
        paths=cache.paths[idx],
    )

    # ---- Visual grids
    rng = np.random.default_rng(a.seed)
    chosen_class_examples = []
    for c_idx in range(len(CLASS_NAMES)):
        c_pos = np.flatnonzero(labels == c_idx)
        pick = rng.choice(c_pos, size=min(a.n_grid, len(c_pos)), replace=False) if len(c_pos) else []
        chosen_class_examples.extend(sorted(int(p) for p in pick))
    save_gradcam_grid(
        cache.images[idx],
        masks,
        ens_cams,
        labels,
        ens_preds,
        shares,
        hits,
        chosen_class_examples,
        a.out / "gradcam_grid.png",
        f"Grad-CAM ({a.split}, {len(a.ckpts)} ckpt(s), target={a.target_mode})",
        cols=a.n_grid,
    )

    err_pos = np.flatnonzero(~correct)
    if len(err_pos) > 0:
        pick_err = err_pos[:12].tolist()
        save_gradcam_grid(
            cache.images[idx],
            masks,
            ens_cams,
            labels,
            ens_preds,
            shares,
            hits,
            pick_err,
            a.out / "gradcam_errors_grid.png",
            f"Grad-CAM misclassified ({a.split}, {len(err_pos)} total errors)",
            cols=min(4, len(pick_err)),
        )

    config = {
        **{k: (str(v) if isinstance(v, Path) else [str(x) for x in v] if isinstance(v, list) else v)
           for k, v in vars(a).items()},
        "n_images": int(len(idx)),
        "device": device_name(device),
        "code_version": code_version(),
        "split_version": SPLIT_VERSION,
        "finished": datetime.now().isoformat(timespec="seconds"),
    }
    (a.out / "config.json").write_text(json.dumps(config, indent=2))

    ov = summary_rows[0]
    print(f"Grad-CAM ({a.split}, n={ov['n']}): mask_share={ov['mask_share_mean']:.4f} "
          f"[{ov['mask_share_ci95_lo']}, {ov['mask_share_ci95_hi']}]  "
          f"pointing_game={ov['pointing_game_mean']:.4f} "
          f"[{ov['pointing_game_ci95_lo']}, {ov['pointing_game_ci95_hi']}]  "
          f"top10_IoU={ov['iou_top10_mask_mean']:.4f} -> {a.out}")


if __name__ == "__main__":
    main()
