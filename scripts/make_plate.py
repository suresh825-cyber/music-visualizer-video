#!/usr/bin/env python3
"""Thumbnail -> 'clean plate': scale to video size and inpaint away static UI (progress bar, static waveform) that the
renderer redraws live. Regions come from the config's "plate" block. Writes preview_<name>.png (before above / after below,
native resolution) so you can LOOK at every region and iterate.

usage: make_plate.py --image thumb.png --config configs/x.json --out plate.png [--preview-dir DIR]
Needs: numpy, opencv-python-headless.
"""
import argparse, json, os
import numpy as np, cv2

def cond_mask(roi, x_abs, c):
    r = roi[..., 2].astype(int); g = roi[..., 1].astype(int); b = roi[..., 0].astype(int); mode = c["mode"]
    if mode == "min_channel": m = roi.min(axis=2) > c["thr"]
    elif mode == "max_channel": m = roi.max(axis=2) > c["thr"]
    elif mode == "pinkbar": m = (r > c["r"]) & (b > c["b"])
    elif mode == "neon_hot": m = (r > c["r"]) & (b > c["b"]) & (g < c["g_max"]) & (r - g > c["rg"])
    elif mode == "neon_core": m = (r > c["r"]) & (g > c["g"]) & (b > c["b"])
    elif mode == "glow": m = (r > c["r"]) & (r - g > c["rg"])
    else: raise SystemExit(f"unknown condition mode {mode}")
    if "x_min" in c: m &= x_abs >= c["x_min"]
    if "x_max" in c: m &= x_abs <= c["x_max"]
    m = m.astype(np.uint8)
    if c.get("dilate"): m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (c["dilate"], c["dilate"])))
    return m

def clean_region(plate, raw, spec):
    x0, y0, x1, y1 = spec["rect"]
    roi = raw[y0:y1, x0:x1].copy(); x_abs = np.arange(x0, x1)[None, :].repeat(roi.shape[0], 0)
    m = np.zeros(roi.shape[:2], np.uint8)
    for c in spec["conditions"]: m = np.maximum(m, cond_mask(roi, x_abs, c))
    for (cx, cy, rad) in spec.get("circles", []): cv2.circle(m, (cx - x0, cy - y0), rad, 1, -1)
    for (ex0, ey0, ex1, ey1) in spec.get("exclude", []): m[max(0, ey0 - y0):max(0, ey1 - y0), max(0, ex0 - x0):max(0, ex1 - x0)] = 0
    d = spec.get("dilate", 9)
    if d: m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (d, d)))
    inp = cv2.inpaint(roi, m, spec.get("radius", 6), cv2.INPAINT_TELEA)
    ms = np.clip(cv2.GaussianBlur(m.astype(np.float32), (0, 0), spec.get("feather", 4))[..., None] * spec.get("feather_gain", 1.6), 0, 1)
    plate[y0:y1, x0:x1] = (roi * (1 - ms) + inp * ms).astype(np.uint8)
    return int(m.sum())

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True); ap.add_argument("--config", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--preview-dir", default=None)
    a = ap.parse_args()
    cfg = json.load(open(a.config)); W, H = cfg.get("size", [1920, 1080])
    im = cv2.imread(a.image, cv2.IMREAD_COLOR)
    if im is None: raise SystemExit("cannot read image")
    ih, iw = im.shape[:2]
    if abs(iw / ih - W / H) > 0.03: print(f"WARNING: image aspect {iw/ih:.3f} differs from video {W/H:.3f}; it will be stretched")
    raw = cv2.resize(im, (W, H), interpolation=cv2.INTER_LANCZOS4); plate = raw.copy()
    pdir = a.preview_dir or os.path.dirname(os.path.abspath(a.out)); os.makedirs(pdir, exist_ok=True)
    for spec in cfg.get("plate", {}).get("clean", []):
        n = clean_region(plate, raw, spec); x0, y0, x1, y1 = spec["rect"]; name = spec.get("name", "region")
        cv2.imwrite(os.path.join(pdir, f"preview_{name}.png"), np.vstack([raw[y0:y1, x0:x1], plate[y0:y1, x0:x1]]))
        print(f"{name}: inpainted {n} px")
    cv2.imwrite(a.out, plate); print("wrote", a.out)

if __name__ == "__main__":
    main()
