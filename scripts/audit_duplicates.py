"""Audit Figshare splits for perceptual near-duplicates, and check non-Figshare Kaggle tumor images.

Uses 64-bit pHash and dHash on the preprocessed 256x256 grayscale slices so resizing and contrast
differences do not hide copies. Writes a CSV of matched pairs with Hamming distances and a judgement
for each pair.

Usage:
    python scripts/audit_duplicates.py --cache cache/cache_256.npz --out_dir results/audit
    python scripts/audit_duplicates.py --cache cache/cache_256.npz --out_dir results/audit --kaggle_dir data/kaggle
"""
import argparse
import csv
import sys
from pathlib import Path

import imagehash
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from brainmri import CLASS_NAMES  # noqa: E402
from brainmri.data import Cache, normalize_intensity, resize_pair  # noqa: E402

POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def hash_images(images_u8, hash_size=8):
    ph = np.empty(len(images_u8), dtype=np.uint64)
    dh = np.empty(len(images_u8), dtype=np.uint64)
    for i, img in enumerate(images_u8):
        pil = Image.fromarray(img)
        ph[i] = np.uint64(int(str(imagehash.phash(pil, hash_size=hash_size)), 16))
        dh[i] = np.uint64(int(str(imagehash.dhash(pil, hash_size=hash_size)), 16))
    return ph, dh


def hamming_u64(arr):
    return POPCOUNT_LUT[arr.view(np.uint8).reshape(-1, 8)].sum(axis=1)


def judge(p_dist, d_dist, same_group, same_split, same_label):
    if p_dist == 0 and d_dist == 0:
        if same_split and same_group:
            return "exact duplicate (same patient and split; no leak)"
        return "BLOCKER: exact duplicate across splits or patients"
    if p_dist <= 4 and d_dist <= 6:
        if same_split and same_group:
            return "near-duplicate adjacent slice (same patient; ok)"
        return "BLOCKER: near-duplicate across splits or patients"
    if not same_split and p_dist <= 6:
        return "review: close cross-split match"
    if not same_label and p_dist <= 8:
        return "review: similar structure with different labels"
    return "adjacent or visually similar slice (ok)"


def audit_figshare(cache, out_csv, max_phash=8):
    ph, dh = hash_images(cache.images)
    rows = []
    for i in range(len(cache.images) - 1):
        p_dists = hamming_u64(ph[i + 1:] ^ ph[i])
        for offset in np.flatnonzero(p_dists <= max_phash):
            j = i + 1 + int(offset)
            pd_val = int(p_dists[offset])
            dd_val = int((int(dh[i]) ^ int(dh[j])).bit_count())
            same_group = cache.groups[i] == cache.groups[j]
            same_split = cache.split[i] == cache.split[j]
            same_label = int(cache.labels[i]) == int(cache.labels[j])
            rows.append({
                "idx_a": i,
                "idx_b": j,
                "path_a": cache.paths[i],
                "path_b": cache.paths[j],
                "split_a": cache.split[i],
                "split_b": cache.split[j],
                "cross_split": int(not same_split),
                "group_a": cache.groups[i],
                "group_b": cache.groups[j],
                "patient_a": cache.patient_ids[i],
                "patient_b": cache.patient_ids[j],
                "class_a": CLASS_NAMES[int(cache.labels[i])],
                "class_b": CLASS_NAMES[int(cache.labels[j])],
                "phash_dist": pd_val,
                "dhash_dist": dd_val,
                "judgement": judge(pd_val, dd_val, same_group, same_split, same_label),
            })

    rows.sort(key=lambda r: (-r["cross_split"], r["phash_dist"], r["dhash_dist"]))
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "idx_a", "idx_b", "path_a", "path_b", "split_a", "split_b", "cross_split",
        "group_a", "group_b", "patient_a", "patient_b", "class_a", "class_b",
        "phash_dist", "dhash_dist", "judgement",
    ]
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    n_cross = sum(r["cross_split"] for r in rows)
    n_block = sum(r["judgement"].startswith("BLOCKER") for r in rows)
    print(f"Figshare audit: {len(rows)} pairs <= {max_phash} phash | cross-split: {n_cross} | blockers: {n_block}")
    print(f"Wrote {out_csv}")
    return ph, dh


def audit_kaggle(kaggle_dir, fig_ph, fig_dh, cache, out_csv, dup_thresh=6, min_per_class=50):
    valid = set(CLASS_NAMES)
    size = cache.images.shape[-1]
    rows, imgs = [], []

    for pth in sorted(kaggle_dir.rglob("*")):
        if not pth.is_file() or pth.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue
        cls = pth.parent.name.lower().strip()
        if cls not in valid:
            continue
        raw = np.array(Image.open(pth).convert("L"), dtype=np.float32)
        img_f, _ = resize_pair(normalize_intensity(raw), np.zeros_like(raw, dtype=np.uint8), size)
        img_u8 = np.round(img_f * 255).astype(np.uint8)
        imgs.append(img_u8)

        pil = Image.fromarray(img_u8)
        p_bit = np.uint64(int(str(imagehash.phash(pil, hash_size=8)), 16))
        d_bit = np.uint64(int(str(imagehash.dhash(pil, hash_size=8)), 16))
        p_dists = hamming_u64(fig_ph ^ p_bit)
        best = int(np.argmin(p_dists))
        min_p = int(p_dists[best])
        min_d = int((int(fig_dh[best]) ^ int(d_bit)).bit_count())

        rows.append({
            "kaggle_path": str(pth.relative_to(kaggle_dir)),
            "class": cls,
            "min_figshare_phash": min_p,
            "min_figshare_dhash": min_d,
            "closest_figshare_path": cache.paths[best],
            "closest_figshare_split": cache.split[best],
            "figshare_dup": int(min_p <= dup_thresh),
            "kaggle_internal_dup": 0,
            "usable": 1,
        })

    if not rows:
        print(f"No tumor class folders found under {kaggle_dir}")
        return

    k_ph, _ = hash_images(np.stack(imgs))
    for i in range(len(rows) - 1):
        if rows[i]["figshare_dup"] or rows[i]["kaggle_internal_dup"]:
            continue
        dists = hamming_u64(k_ph[i + 1:] ^ k_ph[i])
        for offset in np.flatnonzero(dists <= dup_thresh):
            rows[i + 1 + int(offset)]["kaggle_internal_dup"] = 1

    for r in rows:
        r["usable"] = int(not r["figshare_dup"] and not r["kaggle_internal_dup"])

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    usable_ok = True
    for cls in CLASS_NAMES:
        sub = [r for r in rows if r["class"] == cls]
        n_fig = sum(r["figshare_dup"] for r in sub)
        n_int = sum(not r["figshare_dup"] and r["kaggle_internal_dup"] for r in sub)
        n_clean = sum(r["usable"] for r in sub)
        usable_ok = usable_ok and (n_clean >= min_per_class)
        print(f"  {cls:10s}: total={len(sub):4d}  figshare_dup={n_fig:4d}  internal_dup={n_int:3d}  clean={n_clean:4d}")
    print(f"External test usable (>= {min_per_class} clean/class): {'YES' if usable_ok else 'NO'}")
    print(f"Wrote {out_csv}")


p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--cache", type=Path, default=Path("cache/cache_256.npz"))
p.add_argument("--out_dir", type=Path, default=Path("results/audit"))
p.add_argument("--max_phash", type=int, default=8)
p.add_argument("--kaggle_dir", type=Path, default=None)
p.add_argument("--dup_thresh", type=int, default=6)
a = p.parse_args()

cache = Cache(a.cache)
fig_ph, fig_dh = audit_figshare(cache, a.out_dir / "figshare_near_duplicates.csv", a.max_phash)
if a.kaggle_dir:
    audit_kaggle(a.kaggle_dir, fig_ph, fig_dh, cache, a.out_dir / "kaggle_external_audit.csv", a.dup_thresh)