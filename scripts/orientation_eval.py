"""Evaluate classifier accuracy by slice orientation (axial / coronal / sagittal) to check shortcuts.

Takes the orientation CSV from scripts/label_orientation.py and one or more predictions_val.csv
files (e.g., all 5 seeds of B1 ResNet-18 or B1-effnet).

Outputs in --out:
    orientation_class_distribution.csv   slice counts & row shares for class x orientation
    orientation_per_run.csv              per-run accuracy per orientation
    orientation_summary.csv              mean +/- std across runs per orientation (and per class)
    orientation_accuracy.png             class-orientation mix + accuracy by orientation figure

Example:
    python scripts/orientation_eval.py \
        --orientations splits/val_orientations.csv \
        --preds results/B1_*/predictions_val.csv \
        --out results/orientation_B1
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

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from brainmri import CLASS_NAMES  # noqa: E402
from brainmri.plots import INK, INK2, SERIES, SURFACE, _style  # noqa: E402

MAIN_ORIENTATIONS = ["axial", "coronal", "sagittal"]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--orientations", type=Path, required=True, help="CSV from scripts/label_orientation.py")
    p.add_argument("--preds", type=Path, nargs="+", required=True, help="predictions_val.csv file(s)")
    p.add_argument("--out", type=Path, required=True)
    return p.parse_args()


def load_orientations(path: Path) -> tuple[dict[str, dict], list[str]]:
    """Read orientation CSV, rejecting ambiguous or invalid labels."""
    by_path = {}
    oris = set()
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            ori = r.get("orientation", "").strip().lower()
            if not ori:
                continue
            rel = r["relative_path"]
            if ori not in MAIN_ORIENTATIONS:
                raise ValueError(f"Unknown orientation {ori!r} for {rel}")
            if rel in by_path:
                raise ValueError(f"Duplicate orientation label for {rel}")
            label = int(r["label"])
            if not 0 <= label < len(CLASS_NAMES) or CLASS_NAMES[label] != r["class_name"]:
                raise ValueError(f"Class label mismatch for {rel}")
            by_path[rel] = {
                "relative_path": rel,
                "label": label,
                "class_name": r["class_name"],
                "orientation": ori,
            }
            oris.add(ori)
    ordered = [o for o in MAIN_ORIENTATIONS if o in oris] + sorted(oris - set(MAIN_ORIENTATIONS))
    return by_path, ordered


def join_predictions(pred_path: Path, by_path: dict[str, dict]) -> list[dict]:
    """Join one validation prediction file without silently dropping or duplicating slices."""
    with open(pred_path, newline="", encoding="utf-8") as f:
        pred_rows = list(csv.DictReader(f))
    joined = []
    seen = set()
    for r in pred_rows:
        rel = r["relative_path"]
        if rel in seen:
            raise ValueError(f"{pred_path} contains a duplicate prediction for {rel}")
        seen.add(rel)
        info = by_path.get(rel)
        if info is None:
            raise ValueError(f"{pred_path} contains a path absent from the orientation file: {rel}")
        label, pred, correct = int(r["label"]), int(r["pred"]), int(r["correct"])
        if label != info["label"] or correct != int(label == pred):
            raise ValueError(f"{pred_path} has inconsistent label or correctness for {rel}")
        joined.append(
            {
                "orientation": info["orientation"],
                "class_name": info["class_name"],
                "correct": correct,
            }
        )
    missing = set(by_path) - seen
    if missing:
        raise ValueError(f"{pred_path} is missing {len(missing)} labeled slices, e.g. {sorted(missing)[:3]}")
    return joined


def build_distribution(by_path: dict[str, dict], orientations: list[str]) -> list[dict]:
    """Counts and within-class shares of each orientation."""
    rows = []
    recs = list(by_path.values())
    for cname in CLASS_NAMES + ["total"]:
        sub = recs if cname == "total" else [r for r in recs if r["class_name"] == cname]
        n = len(sub)
        row = {"class_name": cname, "n": n}
        for ori in orientations:
            cnt = sum(1 for r in sub if r["orientation"] == ori)
            row[f"{ori}_count"] = cnt
            row[f"{ori}_share"] = round(cnt / n, 4) if n else 0.0
        rows.append(row)
    return rows


def plot_orientation_figure(dist_rows: list[dict], summary_rows: list[dict], orientations: list[str], out_path: Path):
    """2-panel figure: (left) orientation mix per class, (right) accuracy per orientation."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.2), facecolor=SURFACE)

    # Left: stacked bar chart of orientation share by tumor class
    cls_rows = [r for r in dist_rows if r["class_name"] != "total"]
    x = np.arange(len(cls_rows))
    bottom = np.zeros(len(cls_rows))
    for k, ori in enumerate(orientations):
        shares = np.array([r[f"{ori}_share"] for r in cls_rows])
        ax1.bar(x, shares, bottom=bottom, width=0.55, label=ori, color=SERIES[k % len(SERIES)], edgecolor=SURFACE, linewidth=1.5)
        for i, sh in enumerate(shares):
            if sh >= 0.08:
                ax1.text(x[i], bottom[i] + sh / 2, f"{sh:.0%}", ha="center", va="center", color="#ffffff", fontsize=9, fontweight="bold")
        bottom += shares
    _style(ax1)
    ax1.set_xticks(x, [f"{r['class_name']}\n(n={r['n']})" for r in cls_rows], color=INK2)
    ax1.set_ylim(0, 1.02)
    ax1.set_ylabel("share of validation slices", color=INK2)
    ax1.set_title("Slice orientation by class", color=INK, fontsize=11, loc="left", pad=22)
    ax1.legend(frameon=False, fontsize=9, loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=min(4, len(orientations)))

    # Right: accuracy by orientation (mean +/- std across seeds)
    ori_rows = [r for r in summary_rows if r["class_name"] == "all" and r["orientation"] != "overall"]
    for k, r in enumerate(ori_rows):
        vals = r["_values"]
        ax2.bar(k, r["accuracy_mean"], width=0.52, color=SERIES[k % len(SERIES)], edgecolor=SURFACE, linewidth=1.5)
        ax2.errorbar(k, r["accuracy_mean"], yerr=r["accuracy_std"], color=INK, capsize=4, linewidth=1)
        ax2.scatter(np.full(len(vals), k), vals, s=16, color=INK, zorder=3)
        y_top = min(r["accuracy_mean"] + r["accuracy_std"], 1.02)
        ax2.annotate(f"{r['accuracy_mean']:.3f}", (k, y_top),
                     xytext=(0, 4), textcoords="offset points", ha="center", color=INK, fontsize=9)
    _style(ax2)
    ax2.set_xticks(range(len(ori_rows)), [f"{r['orientation']}\n(n={r['n']})" for r in ori_rows], color=INK2)
    all_vals = [v for r in ori_rows for v in r["_values"]]
    lo = min(all_vals) if all_vals else 0.0
    ax2.set_ylim(max(0.0, lo - 0.12), 1.10)
    ax2.set_ylabel("validation accuracy", color=INK2)
    ax2.set_title("Accuracy by slice orientation", color=INK, fontsize=11, loc="left", pad=22)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def main():
    a = parse_args()
    by_path, orientations = load_orientations(a.orientations)
    if not by_path:
        raise RuntimeError(f"No labeled orientations found in {a.orientations}")

    a.out.mkdir(parents=True, exist_ok=True)
    dist_rows = build_distribution(by_path, orientations)
    with open(a.out / "orientation_class_distribution.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(dist_rows[0]))
        w.writeheader()
        w.writerows(dist_rows)

    per_run_rows = []
    # (orientation, class_name) -> list of accuracies across prediction files
    grouped_vals: dict[tuple[str, str], list[float]] = {}
    grouped_n: dict[tuple[str, str], int] = {}

    for pred_path in a.preds:
        run_name = pred_path.parent.name
        joined = join_predictions(pred_path, by_path)

        for ori in ["overall"] + orientations:
            sub_ori = joined if ori == "overall" else [x for x in joined if x["orientation"] == ori]
            if not sub_ori:
                continue
            for cname in ["all"] + CLASS_NAMES:
                sub = sub_ori if cname == "all" else [x for x in sub_ori if x["class_name"] == cname]
                if not sub:
                    continue
                acc = float(np.mean([x["correct"] for x in sub]))
                if cname == "all":
                    per_run_rows.append(
                        {"run": run_name, "orientation": ori, "n": len(sub), "accuracy": round(acc, 4)}
                    )
                grouped_vals.setdefault((ori, cname), []).append(acc)
                grouped_n[(ori, cname)] = len(sub)

    with open(a.out / "orientation_per_run.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(per_run_rows[0]))
        w.writeheader()
        w.writerows(per_run_rows)

    summary_rows = []
    for ori in ["overall"] + orientations:
        for cname in ["all"] + CLASS_NAMES:
            vals = grouped_vals.get((ori, cname))
            if not vals:
                continue
            arr = np.asarray(vals, dtype=np.float64)
            summary_rows.append(
                {
                    "orientation": ori,
                    "class_name": cname,
                    "n": grouped_n[(ori, cname)],
                    "n_runs": len(vals),
                    "accuracy_mean": round(float(arr.mean()), 4),
                    "accuracy_std": round(float(arr.std(ddof=1)) if len(vals) > 1 else 0.0, 4),
                    "accuracy_min": round(float(arr.min()), 4),
                    "accuracy_max": round(float(arr.max()), 4),
                    "_values": vals,
                }
            )

    clean_summary = [{k: v for k, v in r.items() if k != "_values"} for r in summary_rows]
    with open(a.out / "orientation_summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(clean_summary[0]))
        w.writeheader()
        w.writerows(clean_summary)

    (a.out / "orientation_summary.json").write_text(
        json.dumps({"distribution": dist_rows, "accuracy_summary": clean_summary}, indent=2)
    )
    plot_orientation_figure(dist_rows, summary_rows, orientations, a.out / "orientation_accuracy.png")

    print("Orientation class distribution (val):")
    for r in dist_rows:
        parts = ", ".join(f"{o}={r[f'{o}_count']} ({r[f'{o}_share']:.0%})" for o in orientations)
        print(f"  {r['class_name']:11s} (n={r['n']:3d}): {parts}")
    print("\nAccuracy by orientation:")
    for r in clean_summary:
        if r["class_name"] == "all":
            print(f"  {r['orientation']:10s} (n={r['n']:3d}): {r['accuracy_mean']:.4f} ± {r['accuracy_std']:.4f}")
    print(f"Saved outputs to {a.out}")


if __name__ == "__main__":
    main()
