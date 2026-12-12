"""Measure FID, KID, and B1 classifier label agreement on a synthetic .npz set.

Compares synthetic images against the real training split in cache_256.npz (per class and overall),
and checks how often the B1 checkpoints predict the synthetic image's intended class.

Usage:
    python scripts/synthetic_quality.py \
        --cache cache/cache_256.npz \
        --synthetic syn/E1s03.npz \
        --ckpts checkpoints/B1_standard_resnet18_seed*/best.pt \
        --out_csv results/synthetic_quality_E1s03.csv
"""
import argparse
import csv
import glob
import sys
from pathlib import Path

import numpy as np
import torch
from torchmetrics.image.fid import FrechetInceptionDistance
from torchmetrics.image.kid import KernelInceptionDistance

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from brainmri import CLASS_NAMES  # noqa: E402
from brainmri.data import Cache, IMAGENET_MEAN, IMAGENET_STD, make_transform  # noqa: E402
from brainmri.models import build_model  # noqa: E402
from brainmri.utils import pick_device  # noqa: E402


def to_rgb_u8(imgs):
    return torch.from_numpy(imgs).unsqueeze(1).expand(-1, 3, -1, -1).contiguous()


@torch.no_grad()
def fid_and_kid(real_u8, syn_u8, device, batch_size=64):
    fid = FrechetInceptionDistance(feature=2048, normalize=False).to(device)
    subset = min(100, len(real_u8) - 1, len(syn_u8) - 1)
    kid = KernelInceptionDistance(feature=2048, subset_size=subset, normalize=False).to(device)
    for i in range(0, len(real_u8), batch_size):
        b = real_u8[i:i + batch_size].to(device)
        fid.update(b, real=True)
        kid.update(b, real=True)
    for i in range(0, len(syn_u8), batch_size):
        b = syn_u8[i:i + batch_size].to(device)
        fid.update(b, real=False)
        kid.update(b, real=False)
    k_mean, k_std = kid.compute()
    return float(fid.compute().item()), float(k_mean.item()), float(k_std.item())


@torch.no_grad()
def b1_agreement(syn_u8, syn_labels, ckpts, device, batch_size=64):
    mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)
    agrees, probs_true = [], []

    for ckpt in ckpts:
        ck = torch.load(ckpt, map_location=device, weights_only=False)
        cfg = ck["config"]
        model = build_model(cfg["model"], pretrained=False).to(device)
        model.load_state_dict(ck["model"])
        model.eval()
        tf = make_transform("none", cfg["img_size"])

        preds, probs = [], []
        for i in range(0, len(syn_u8), batch_size):
            batch = [tf(torch.from_numpy(im).float().div_(255.0).unsqueeze(0)).clamp_(0, 1)
                     for im in syn_u8[i:i + batch_size]]
            x = (torch.stack(batch).to(device).expand(-1, 3, -1, -1) - mean) / std
            pr = torch.softmax(model(x).float(), dim=1).cpu().numpy()
            preds.append(pr.argmax(axis=1))
            probs.append(pr)

        preds = np.concatenate(preds)
        probs = np.concatenate(probs)
        agrees.append((preds == syn_labels).astype(np.float32))
        probs_true.append(probs[np.arange(len(syn_labels)), syn_labels])

    return np.stack(agrees), np.stack(probs_true)


p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--cache", type=Path, default=Path("cache/cache_256.npz"))
p.add_argument("--synthetic", type=Path, required=True)
p.add_argument("--ckpts", nargs="+", required=True)
p.add_argument("--out_csv", type=Path, required=True)
p.add_argument("--batch_size", type=int, default=64)
p.add_argument("--min_gpu_gb", type=float, default=0.0)
a = p.parse_args()

device = pick_device(a.min_gpu_gb)
ckpts = []
for pat in a.ckpts:
    hits = sorted(glob.glob(pat))
    ckpts.extend(hits if hits else [pat])
if not ckpts:
    sys.exit("No checkpoints found.")

cache = Cache(a.cache)
tr = cache.indices("train")
real_u8, real_y = cache.images[tr], cache.labels[tr]

syn = np.load(a.synthetic, allow_pickle=False)
syn_u8, syn_y = syn["images"], syn["labels"].astype(np.int64)

real_rgb = to_rgb_u8(real_u8)
syn_rgb = to_rgb_u8(syn_u8)
agree, p_true = b1_agreement(syn_u8, syn_y, ckpts, device, a.batch_size)

rows = []
for c, name in enumerate(CLASS_NAMES):
    rm, sm = real_y == c, syn_y == c
    if not sm.any():
        continue
    fid_v, kid_m, kid_s = fid_and_kid(real_rgb[rm], syn_rgb[sm], device, a.batch_size)
    acc = agree[:, sm].mean(axis=1)
    pr = p_true[:, sm].mean(axis=1)
    rows.append({
        "synthetic_set": a.synthetic.stem,
        "class": name,
        "n_real": int(rm.sum()),
        "n_syn": int(sm.sum()),
        "fid": round(fid_v, 3),
        "kid_mean": round(kid_m, 5),
        "kid_std": round(kid_s, 5),
        "n_ckpts": len(ckpts),
        "b1_agree_mean": round(float(acc.mean()), 4),
        "b1_agree_std": round(float(acc.std(ddof=1)) if len(ckpts) > 1 else 0.0, 4),
        "b1_prob_mean": round(float(pr.mean()), 4),
    })

fid_all, kid_m_all, kid_s_all = fid_and_kid(real_rgb, syn_rgb, device, a.batch_size)
acc_all = agree.mean(axis=1)
pr_all = p_true.mean(axis=1)
rows.append({
    "synthetic_set": a.synthetic.stem,
    "class": "all",
    "n_real": int(len(real_u8)),
    "n_syn": int(len(syn_u8)),
    "fid": round(fid_all, 3),
    "kid_mean": round(kid_m_all, 5),
    "kid_std": round(kid_s_all, 5),
    "n_ckpts": len(ckpts),
    "b1_agree_mean": round(float(acc_all.mean()), 4),
    "b1_agree_std": round(float(acc_all.std(ddof=1)) if len(ckpts) > 1 else 0.0, 4),
    "b1_prob_mean": round(float(pr_all.mean()), 4),
})

a.out_csv.parent.mkdir(parents=True, exist_ok=True)
with open(a.out_csv, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)

for r in rows:
    print(f"{r['class']:10s}  n={r['n_syn']:4d}  FID={r['fid']:7.3f}  "
          f"KID={r['kid_mean']:.5f}±{r['kid_std']:.5f}  "
          f"B1_agree={r['b1_agree_mean']:.4f}±{r['b1_agree_std']:.4f}")