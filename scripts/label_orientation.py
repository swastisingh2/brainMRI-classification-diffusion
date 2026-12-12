"""Interactive local web tool to label slice orientation (axial / coronal / sagittal) on validation.

Reads images from the preprocessed .npz cache (no external web calls, no dependencies beyond
matplotlib/numpy/standard library) and writes labels immediately to a CSV so you can stop and
resume anytime. Tumor class labels are hidden by default to prevent annotation bias.

Keyboard shortcuts in the browser UI:
    1 or A   axial (top-down horizontal slice)
    2 or C   coronal (front-to-back vertical slice)
    3 or S   sagittal (side-view profile slice)
    4 or U   uncertain
    Left / Right   previous / next slice
    N        jump to next unlabeled slice
    M        toggle tumor mask overlay

Usage:
    python scripts/label_orientation.py --cache cache/cache_256.npz --out splits/val_orientations.csv
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import sys
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.image as mpimg  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from brainmri import CLASS_NAMES  # noqa: E402
from brainmri.data import Cache  # noqa: E402

VALID_ORIENTATIONS = ("axial", "coronal", "sagittal", "uncertain")

HTML_PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>MRI Slice Orientation Labeler</title>
<style>
  body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; background: #141619; color: #eceef0; margin: 0; padding: 24px; }
  .wrap { max-width: 860px; margin: 0 auto; }
  .top { display: flex; justify-content: space-between; align-items: baseline; margin-bottom: 12px; gap: 16px; flex-wrap: wrap; }
  .progress { font-size: 14px; color: #9aa4af; }
  .counts { font-size: 13px; color: #b8c2cc; }
  .stage { display: grid; grid-template-columns: 420px 1fr; gap: 24px; align-items: start; background: #1d2025; padding: 20px; border-radius: 10px; }
  .imgbox { position: relative; width: 400px; height: 400px; background: #000; border-radius: 6px; overflow: hidden; display: flex; align-items: center; justify-content: center; }
  .imgbox img { width: 100%; height: 100%; object-fit: contain; image-rendering: pixelated; }
  .btns { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; margin-top: 12px; }
  button { padding: 12px 14px; font-size: 15px; border-radius: 6px; border: 1px solid #39404a; background: #262b33; color: #eceef0; cursor: pointer; font-weight: 600; }
  button:hover { background: #313844; }
  button.active { background: #256abf; border-color: #6da7ec; }
  .nav { display: flex; gap: 8px; margin-top: 16px; flex-wrap: wrap; }
  .nav button { padding: 8px 12px; font-size: 13px; font-weight: 500; }
  .meta { font-size: 13px; color: #9aa4af; line-height: 1.6; margin-top: 12px; }
  .guide { font-size: 13px; color: #c7cfd8; background: #15181c; padding: 12px; border-radius: 6px; line-height: 1.5; }
  code { background: #2a3038; padding: 2px 6px; border-radius: 4px; }
</style>
</head>
<body>
<div class="wrap">
  <div class="top">
    <h2 style="margin:0;">Slice Orientation Labeler</h2>
    <div class="progress" id="progress">Loading...</div>
  </div>
  <div class="counts" id="counts"></div>
  <div class="stage" style="margin-top:12px;">
    <div>
      <div class="imgbox"><img id="sliceImg" alt="MRI slice" /></div>
      <div class="nav">
        <button onclick="step(-1)">&larr; Prev</button>
        <button onclick="step(1)">Next &rarr;</button>
        <button onclick="jumpUnlabeled()">Next Unlabeled (N)</button>
        <button onclick="toggleMask()">Mask Overlay (M)</button>
        <button onclick="toggleClass()">Reveal Class</button>
      </div>
    </div>
    <div>
      <div class="guide">
        <strong>Quick guide</strong><br/>
        <code>1 / A</code> <strong>Axial</strong>: top-down oval brain, eyes/nose at top or bottom, two hemispheres symmetric L/R.<br/>
        <code>2 / C</code> <strong>Coronal</strong>: front-on view, ears/temporal lobes on left &amp; right, neck/brainstem centered below.<br/>
        <code>3 / S</code> <strong>Sagittal</strong>: side profile showing nose, corpus callosum arch, cerebellum, spinal cord.<br/>
        <code>4 / U</code> <strong>Uncertain</strong>: ambiguous or edge slice.
      </div>
      <div class="btns">
        <button id="btn-axial" onclick="label('axial')">1 / A: Axial</button>
        <button id="btn-coronal" onclick="label('coronal')">2 / C: Coronal</button>
        <button id="btn-sagittal" onclick="label('sagittal')">3 / S: Sagittal</button>
        <button id="btn-uncertain" onclick="label('uncertain')">4 / U: Uncertain</button>
      </div>
      <div class="meta" id="meta"></div>
    </div>
  </div>
</div>
<script>
let items = [];
let idx = 0;
let showMask = false;
let showClass = false;

async function loadState() {
  const r = await fetch('/api/state');
  const d = await r.json();
  items = d.items;
  const firstUnlabeled = items.findIndex(x => !x.orientation);
  idx = firstUnlabeled >= 0 ? firstUnlabeled : 0;
  render();
}

function render() {
  const it = items[idx];
  document.getElementById('sliceImg').src = `/api/image/${idx}?mask=${showMask ? 1 : 0}`;
  const done = items.filter(x => x.orientation).length;
  document.getElementById('progress').textContent = `Slice ${idx + 1} / ${items.length}  (${done} / ${items.length} labeled)`;
  const tally = {axial: 0, coronal: 0, sagittal: 0, uncertain: 0};
  for (const x of items) if (x.orientation) tally[x.orientation] = (tally[x.orientation] || 0) + 1;
  document.getElementById('counts').textContent =
    `Axial: ${tally.axial}  |  Coronal: ${tally.coronal}  |  Sagittal: ${tally.sagittal}  |  Uncertain: ${tally.uncertain}`;
  for (const k of ['axial', 'coronal', 'sagittal', 'uncertain']) {
    document.getElementById('btn-' + k).classList.toggle('active', it.orientation === k);
  }
  document.getElementById('meta').innerHTML =
    `<strong>File:</strong> ${it.relative_path}<br/>` +
    `<strong>Group:</strong> ${it.split_group} &nbsp; <strong>Current:</strong> ${it.orientation || '(unlabeled)'}<br/>` +
    `<strong>True class:</strong> ${showClass ? it.class_name : '(hidden to prevent bias)'}`;
}

async function label(val) {
  const it = items[idx];
  it.orientation = val;
  await fetch('/api/label', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({relative_path: it.relative_path, orientation: val})
  });
  const nextUn = items.findIndex((x, i) => i > idx && !x.orientation);
  if (nextUn >= 0) idx = nextUn;
  else if (idx < items.length - 1) idx += 1;
  render();
}

function step(d) { idx = Math.max(0, Math.min(items.length - 1, idx + d)); render(); }
function jumpUnlabeled() {
  const next = items.findIndex((x, i) => i > idx && !x.orientation);
  const wrap = next >= 0 ? next : items.findIndex(x => !x.orientation);
  if (wrap >= 0) idx = wrap;
  render();
}
function toggleMask() { showMask = !showMask; render(); }
function toggleClass() { showClass = !showClass; render(); }

document.addEventListener('keydown', (e) => {
  const k = e.key.toLowerCase();
  if (k === '1' || k === 'a') label('axial');
  else if (k === '2' || k === 'c') label('coronal');
  else if (k === '3' || k === 's') label('sagittal');
  else if (k === '4' || k === 'u') label('uncertain');
  else if (e.key === 'ArrowLeft') step(-1);
  else if (e.key === 'ArrowRight') step(1);
  else if (k === 'n') jumpUnlabeled();
  else if (k === 'm') toggleMask();
});

loadState();
</script>
</body>
</html>
"""


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cache", type=Path, required=True, help="preprocessed .npz cache (e.g. cache_256.npz)")
    p.add_argument("--out", type=Path, default=Path("splits/val_orientations.csv"))
    p.add_argument("--split", choices=["val", "train"], default="val")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--no_browser", action="store_true")
    return p.parse_args()


def render_png(gray_u8: np.ndarray, mask_u8: np.ndarray, overlay_mask: bool) -> bytes:
    """Encode a 2D uint8 slice (with optional cyan mask highlight) into PNG bytes."""
    rgb = np.stack([gray_u8, gray_u8, gray_u8], axis=-1).astype(np.float32) / 255.0
    if overlay_mask and mask_u8.any():
        m = mask_u8 > 0
        rgb[m, 0] *= 0.4
        rgb[m, 1] = np.clip(rgb[m, 1] * 0.5 + 0.5, 0.0, 1.0)
        rgb[m, 2] = np.clip(rgb[m, 2] * 0.5 + 0.5, 0.0, 1.0)
    buf = io.BytesIO()
    mpimg.imsave(buf, rgb, format="png")
    return buf.getvalue()


def save_csv(path: Path, records: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["relative_path", "patient_id", "split_group", "label", "class_name", "orientation"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(records)


def main():
    a = parse_args()
    cache = Cache(a.cache)
    idx = cache.indices(a.split)

    existing = {}
    if a.out.exists():
        with open(a.out, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r.get("orientation") in VALID_ORIENTATIONS:
                    existing[r["relative_path"]] = r["orientation"]

    records = []
    for j in idx:
        rel = str(cache.paths[j])
        lbl = int(cache.labels[j])
        records.append(
            {
                "relative_path": rel,
                "patient_id": str(cache.patient_ids[j]),
                "split_group": str(cache.groups[j]),
                "label": lbl,
                "class_name": CLASS_NAMES[lbl],
                "orientation": existing.get(rel, ""),
            }
        )
    by_path = {r["relative_path"]: r for r in records}
    save_csv(a.out, records)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):  # noqa: A002
            return

        def _send_json(self, payload: dict, status=HTTPStatus.OK):
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            parsed = urlparse(self.path)
            if parsed.path == "/":
                body = HTML_PAGE.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if parsed.path == "/api/state":
                self._send_json({"items": records})
                return
            if parsed.path.startswith("/api/image/"):
                pos = int(parsed.path.rsplit("/", 1)[-1])
                qs = parse_qs(parsed.query)
                overlay = qs.get("mask", ["0"])[0] == "1"
                j = idx[pos]
                png = render_png(cache.images[j], cache.masks[j], overlay)
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "image/png")
                self.send_header("Content-Length", str(len(png)))
                self.end_headers()
                self.wfile.write(png)
                return
            self.send_error(HTTPStatus.NOT_FOUND)

        def do_POST(self):
            if self.path != "/api/label":
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            rel = payload["relative_path"]
            ori = payload["orientation"]
            if rel not in by_path or ori not in VALID_ORIENTATIONS:
                self._send_json({"error": "invalid payload"}, status=HTTPStatus.BAD_REQUEST)
                return
            by_path[rel]["orientation"] = ori
            save_csv(a.out, records)
            self._send_json({"ok": True})

    url = f"http://127.0.0.1:{a.port}/"
    print(f"Loaded {len(records)} {a.split} slices ({len(existing)} already labeled).")
    print(f"Saving labels to {a.out}")
    print(f"Open {url} in your browser (Ctrl+C to stop).")
    if not a.no_browser:
        webbrowser.open(url)
    ThreadingHTTPServer(("127.0.0.1", a.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
