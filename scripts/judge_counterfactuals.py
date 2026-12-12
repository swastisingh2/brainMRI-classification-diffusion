"""Fast independent-judge evaluation of saved Phase 3 counterfactual .npz files.

Scores already-generated counterfactuals_unconstrained.npz and counterfactuals_constrained.npz
against all 5 EfficientNet-B0 (B1-effnet) checkpoints in seconds—no image regeneration needed.

Usage:
    python scripts/judge_counterfactuals.py ^
        --cf_dirs results/cf_men_to_gli_lora_s05 results/cf_gli_to_men_lora_s05 results/cf_men_to_pit_lora_s05 results/cf_pit_to_men_lora_s05 ^
        --b1_ckpt checkpoints/B1_standard_resnet18_seed0_20261126-011141/best.pt ^
        --judge_glob "checkpoints/B1-effnet_standard_efficientnet_b0_seed*/best.pt" ^
        --out results/cf_judge_summary.csv
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from brainmri import CLASS_NAMES  # noqa: E402
from brainmri.data import IMAGENET_MEAN, IMAGENET_STD  # noqa: E402
from brainmri.models import build_model  # noqa: E402
from brainmri.utils import pick_device  # noqa: E402


def load_clf(ckpt_path: Path, device: torch.device):
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ck["config"]
    model = build_model(cfg["model"], pretrained=False).to(device).eval()
    model.load_state_dict(ck["model"])
    return model, int(cfg.get("img_size", 224))


@torch.no_grad()
def predict_batch(model, imgs_u8: np.ndarray, img_size: int, device: torch.device) -> np.ndarray:
    """(N, H, W) uint8 -> (N, 3) softmax probabilities."""
    mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)
    x = torch.from_numpy(imgs_u8.astype(np.float32) / 255.0)[:, None].to(device)
    x = x.expand(-1, 3, -1, -1)
    x = F.interpolate(x, size=(img_size, img_size), mode="bilinear", antialias=True, align_corners=False)
    x = (x - mean) / std
    return torch.softmax(model(x), dim=1).cpu().numpy()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cf_dirs", type=Path, nargs="+", required=True, help="Counterfactual output directories")
    p.add_argument("--b1_ckpt", type=Path, required=True, help="Primary B1 ResNet-18 checkpoint (best.pt)")
    p.add_argument(
        "--judge_glob",
        default="checkpoints/B1-effnet_standard_efficientnet_b0_seed*/best.pt",
        help="Glob pattern matching EfficientNet-B0 judge checkpoints",
    )
    p.add_argument("--out", type=Path, default=Path("results/cf_judge_summary.csv"))
    p.add_argument("--min_gpu_gb", type=float, default=0.0)
    a = p.parse_args()

    device = pick_device(a.min_gpu_gb)
    judge_paths = [Path(x) for x in sorted(glob.glob(a.judge_glob))]
    if not judge_paths:
        raise FileNotFoundError(f"No judge checkpoints matched: {a.judge_glob}")

    print(f"Loaded B1: {a.b1_ckpt.parent.name}")
    b1_model, b1_size = load_clf(a.b1_ckpt, device)

    judges = []
    for jp in judge_paths:
        m, sz = load_clf(jp, device)
        judges.append((jp.parent.name, m, sz))
    print(f"Loaded {len(judges)} EfficientNet-B0 judge checkpoints on {device}.\n")

    rows = []
    header = (
        f"{'Direction':24s} {'Mode':13s} {'n':>3s} | {'B1 Flip':>8s} | "
        f"{'EffNet Mean±SD':>16s} | {'EffNet Ens':>10s} | {'Agree|B1Flip':>12s}"
    )
    print(header)
    print("-" * len(header))

    for cf_dir in a.cf_dirs:
        cfg = json.loads((cf_dir / "config.json").read_text(encoding="utf-8"))
        src_cls, tgt_cls = cfg["source_class"], cfg["target_class"]
        tgt_idx = CLASS_NAMES.index(tgt_cls)
        direction = f"{src_cls} -> {tgt_cls}"

        for mode in ("unconstrained", "constrained"):
            npz_path = cf_dir / f"counterfactuals_{mode}.npz"
            if not npz_path.exists():
                continue
            z = np.load(npz_path, allow_pickle=False)
            cf_imgs = z["images"]
            n = len(cf_imgs)

            b1_probs = predict_batch(b1_model, cf_imgs, b1_size, device)
            b1_flips = (np.argmax(b1_probs, axis=1) == tgt_idx)
            b1_rate = float(b1_flips.mean())

            seed_rates = []
            prob_sum = np.zeros((n, len(CLASS_NAMES)), dtype=np.float64)
            agree_rates = []

            for _, j_model, j_size in judges:
                j_probs = predict_batch(j_model, cf_imgs, j_size, device)
                prob_sum += j_probs
                j_flips = (np.argmax(j_probs, axis=1) == tgt_idx)
                seed_rates.append(float(j_flips.mean()))
                if b1_flips.sum() > 0:
                    agree_rates.append(float((j_flips & b1_flips).sum() / b1_flips.sum()))

            ens_flips = (np.argmax(prob_sum / len(judges), axis=1) == tgt_idx)
            ens_rate = float(ens_flips.mean())
            ens_agree = float((ens_flips & b1_flips).sum() / b1_flips.sum()) if b1_flips.sum() > 0 else float("nan")

            mean_r = float(np.mean(seed_rates))
            std_r = float(np.std(seed_rates, ddof=1)) if len(seed_rates) > 1 else 0.0
            agree_mean = float(np.mean(agree_rates)) if agree_rates else float("nan")

            print(
                f"{direction:24s} {mode:13s} {n:3d} | {b1_rate:7.1%} | "
                f"{mean_r:7.1%} ± {std_r:5.1%} | {ens_rate:9.1%} | {ens_agree:11.1%}"
            )

            rows.append(
                {
                    "direction": direction,
                    "mode": mode,
                    "n": n,
                    "n_judges": len(judges),
                    "b1_flip_rate": round(b1_rate, 4),
                    "effnet_flip_mean": round(mean_r, 4),
                    "effnet_flip_std": round(std_r, 4),
                    "effnet_ensemble_flip_rate": round(ens_rate, 4),
                    "effnet_agree_given_b1_flip_mean": round(agree_mean, 4) if not np.isnan(agree_mean) else "",
                    "effnet_ensemble_agree_given_b1_flip": round(ens_agree, 4) if not np.isnan(ens_agree) else "",
                }
            )

    a.out.parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\nSaved summary to {a.out}")


if __name__ == "__main__":
    main()