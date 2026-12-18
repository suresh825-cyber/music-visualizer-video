#!/usr/bin/env python3
"""Animate a thumbnail 'clean plate' to a song. Everything is driven by a JSON config (see configs/).

  build : analyse -> plate -> render in resumable chunks -> concat -> mux the ORIGINAL audio
  test  : render a few frames into one contact sheet (look at it before the long render!)

  python3 render_video.py test  --config C.json --features F.npz --plate P.png --times 1 40 139.1 --out sheet.png
  python3 render_video.py build --config C.json --image thumb.png --audio song.wav --outdir OUT [--budget 240]

Needs: ffmpeg, numpy, opencv-python-headless, pillow.
"""
import argparse, copy, json, math, os, random, subprocess, sys, time
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)

DEFAULTS = {
    "fps": 30, "size": [1920, 1080], "seed": 7,
    "title_glow": {"enabled": True, "region": [700, 0, 1920, 930], "threshold": 215, "blur": 11, "base": 0.07, "bass": 0.38},
    "halos": [], "flicker": [], "lotus_like": [],
    "bars": {"enabled": True, "layout": "center_bass", "count": 100, "x0": 170, "spacing": 16, "baseline": 1033, "max_up": 92, "min_up": 6,
             "down_ratio": 0.5, "width": 7, "color_bgr": [190, 40, 255], "core_bgr": [245, 235, 255], "glow_sigma": 8, "glow_gain": 1.7,
             "ramp_floor": 0.28, "ramp_len": 22, "center_boost": 0.38},
    "progress": {"enabled": False, "rect": [1125, 806, 1842, 872], "track": [1259, 1730, 838], "left_x": 1145, "right_x": 1760,
                 "total_label": "auto", "font_size": 27, "font": "assets/Poppins-SemiBold.ttf", "knob_radius": 15},
    "ring": {"enabled": False, "center": [1497, 924], "radius": 60},
    "hearts": {"enabled": False, "count": 12, "left_count": 4, "x": [1010, 1880], "left_x": [12, 130], "speed": [70, 125], "amp": [14, 38],
               "sizes": [28, 40, 54, 70], "alpha": [0.45, 0.8], "color_rgb": [255, 80, 150]},
    "petals": {"enabled": False, "count": 16, "x": [850, 2150], "speed": [55, 105], "wind": [-48, -22], "amp": [18, 40], "size": [34, 72], "alpha": [0.55, 0.9]},
    "sparkles": {"enabled": False, "points": []},
    "fireflies": {"enabled": False, "groups": []},
    "glints": {"enabled": False, "region": [900, 745, 1830, 880], "count": 34},
    "events": {"enabled": False, "flash": 0.55, "burst_count": 40},
    "zoom": {"max": 0.03, "anchor": [960, 540], "drift": 10, "punch": 0.006, "event_punch": 0.02},
    "fade": {"in": 0.8, "out": 1.5},
}

def deep_merge(a, b):
    out = copy.deepcopy(a)
    for k, v in b.items():
        out[k] = deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out

# ---------------------------------------------------------------- sprites
def heart_sprite(size, col):
    S = 160; im = Image.new("RGBA", (S, S), (0, 0, 0, 0)); d = ImageDraw.Draw(im); pts = []
    for k in range(0, 360, 3):
        t = math.radians(k); x = 16 * math.sin(t) ** 3
        y = 13 * math.cos(t) - 5 * math.cos(2 * t) - 2 * math.cos(3 * t) - math.cos(4 * t)
        pts.append((S / 2 + x * 4.1, S / 2 - y * 4.1 + 4))
    d.polygon(pts, fill=tuple(col) + (255,))
    a = np.array(im).astype(np.float32); core = a.copy(); gl = cv2.GaussianBlur(a, (0, 0), 9); a = np.maximum(core, gl * 1.3)
    a[..., 3] = np.clip(np.maximum(core[..., 3], gl[..., 3] * 1.1), 0, 255)
    return cv2.resize(np.clip(a, 0, 255).astype(np.uint8), (size, size), interpolation=cv2.INTER_AREA)

def star_sprite(size):
    S = 128; im = np.zeros((S, S), np.float32); c = S // 2
    for k in range(S):
        d = abs(k - c) + 1; im[c, k] = max(im[c, k], 1.0 / (1 + d * .08)); im[k, c] = max(im[k, c], 1.0 / (1 + d * .08))
    im = cv2.GaussianBlur(im, (0, 0), 1.6) * 2.2
    yy, xx = np.mgrid[0:S, 0:S].astype(np.float32); r = np.sqrt((xx - c) ** 2 + (yy - c) ** 2)
    im = np.clip(im + np.exp(-r * r / (2 * 9 ** 2)) * .9, 0, 1)
    return cv2.resize(im, (size, size), interpolation=cv2.INTER_AREA)

def petal_sprite():
    S = 96; im = np.zeros((S, S, 4), np.float32); pts = []
    for u in np.linspace(0, 1, 24): pts.append((S / 2 - 17 * math.sin(math.pi * u) ** 0.75 * (1 - .3 * u), 10 + u * 74))
    for u in np.linspace(1, 0, 24): pts.append((S / 2 + 17 * math.sin(math.pi * u) ** 0.75 * (1 - .3 * u), 10 + u * 74))
    mask = np.zeros((S, S), np.uint8); cv2.fillPoly(mask, [np.array(pts, np.int32)], 255)
    mask = cv2.GaussianBlur(mask, (0, 0), 1.2).astype(np.float32) / 255; yy = np.linspace(0, 1, S)[:, None]
    col = np.array([175, 120, 255], np.float32) * (1 - yy[..., None] * .35) + np.array([205, 190, 255], np.float32) * (yy[..., None] * .35)
    im[..., :3] = np.broadcast_to(col, (S, S, 3)); im[..., 3] = mask * 255
    return im.astype(np.uint8)

# ---------------------------------------------------------------- renderer
class Renderer:
    def __init__(self, cfg_path, feat_path, plate_path):
        self.cfg = deep_merge(DEFAULTS, json.load(open(cfg_path)))
        c = self.cfg; self.W, self.H = c["size"]; self.fps = c["fps"]
        F = np.load(feat_path); self.bands, self.bass, self.kick, self.dur = F["bands"], F["bass"], F["kick"], float(F["dur"])
        self.nf = int(self.dur * self.fps) + 1
        self.plate = cv2.imread(plate_path); assert self.plate is not None and self.plate.shape[1] == self.W
        entry = float(F["entry"]) if "entry" in F.files else -1.0
        self.events = ([(entry, 0.6)] if entry > 0 else []) + [(float(d), 1.0) for d in (F["drops"] if "drops" in F.files else [])]
        if not c["events"]["enabled"]: self.events = []
        # title glow
        tg = c["title_glow"]; self.gl = None
        if tg["enabled"]:
            x0, y0, x1, y1 = tg["region"]; roi = self.plate[y0:y1, x0:x1]
            m = (roi.max(axis=2) > tg["threshold"]).astype(np.float32)[..., None]
            self.gl = np.clip(cv2.GaussianBlur(m * roi.astype(np.float32), (0, 0), tg["blur"]), 0, 255).astype(np.uint8)
        self._gd = {}; self.rng = random.Random(c["seed"])
        rr = self.rng; hc = c["hearts"]
        if hc["enabled"]:
            self.hsp = {s: heart_sprite(s, hc["color_rgb"]) for s in hc["sizes"]}
            self.hearts = [dict(x=rr.uniform(*(hc["left_x"] if i >= hc["count"] else hc["x"])), sp=rr.uniform(*hc["speed"]), amp=rr.uniform(*hc["amp"]),
                                fq=rr.uniform(.5, 1.1), ph=rr.uniform(0, 6.28), sz=rr.choice(hc["sizes"]), off=rr.uniform(0, 14), al=rr.uniform(*hc["alpha"]))
                           for i in range(hc["count"] + hc["left_count"])]
        sc = c["sparkles"]
        if sc["enabled"]:
            self.stars = {s: star_sprite(s) for s in (24, 36, 52)}
            self.sparks = [dict(x=x, y=y, per=rr.uniform(1.8, 3.6), ph=rr.uniform(0, 6.28), sz=rr.choice([24, 36, 52])) for x, y in sc["points"]]
        pc = c["petals"]; self.pet = petal_sprite()
        if pc["enabled"] or c["events"]["enabled"]:
            self.petals = [dict(x0=rr.uniform(*pc["x"]), sp=rr.uniform(*pc["speed"]), wind=rr.uniform(*pc["wind"]), amp=rr.uniform(*pc["amp"]), fq=rr.uniform(.5, 1.2),
                                ph=rr.uniform(0, 6.28), size=rr.uniform(*pc["size"]), rot=rr.uniform(-80, 80), off=rr.uniform(0, 30), al=rr.uniform(*pc["alpha"]))
                           for _ in range(pc["count"])]
            self.burst = [dict(ang=math.radians(rr.uniform(-155, -25)), sp=rr.uniform(260, 620), rot=rr.uniform(-240, 240), size=rr.uniform(30, 62), life=rr.uniform(2.4, 3.6))
                          for _ in range(c["events"]["burst_count"])]
        fc = c["fireflies"]
        if fc["enabled"]:
            self.fire = [dict(bx=rr.uniform(*g["x"]), by=rr.uniform(*g["y"]), sp=rr.uniform(.4, .9), ph=rr.uniform(0, 6.28), tw=rr.uniform(.8, 2.0))
                         for g in fc["groups"] for _ in range(g["count"])]
        gc = c["glints"]
        if gc["enabled"]:
            x0, y0, x1, y1 = gc["region"]
            self.glint = [dict(x=rr.uniform(x0, x1), y=rr.uniform(y0, y1), L=rr.randint(8, 26), per=rr.uniform(1.2, 3.2), ph=rr.uniform(0, 6.28)) for _ in range(gc["count"])]
        pg = c["progress"]
        if pg["enabled"]:
            fp = pg["font"] if os.path.isabs(pg["font"]) else os.path.join(ROOT, pg["font"])
            if not os.path.exists(fp): fp = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
            self.pfont = ImageFont.truetype(fp, pg["font_size"])
            tl = pg["total_label"]; self.total = f"{int(self.dur) // 60:02d}:{int(self.dur) % 60:02d}" if tl == "auto" else tl

    # --- helpers
    def gdisc(self, r):
        r = int(r)
        if r not in self._gd:
            yy, xx = np.mgrid[-r:r + 1, -r:r + 1].astype(np.float32)
            self._gd[r] = np.exp(-(xx * xx + yy * yy) / (2 * (r / 2.2) ** 2))[..., None]
        return self._gd[r]

    def add_glow(self, dst, cx, cy, r, col, gain):
        if gain <= 0.01: return
        g = self.gdisc(r); r = int(r); x0, y0 = int(cx) - r, int(cy) - r
        X0, Y0, X1, Y1 = max(0, x0), max(0, y0), min(self.W, x0 + 2 * r + 1), min(self.H, y0 + 2 * r + 1)
        if X1 <= X0 or Y1 <= Y0: return
        s = g[Y0 - y0:Y1 - y0, X0 - x0:X1 - x0] * gain * np.array(col, np.float32)
        dst[Y0:Y1, X0:X1] = np.clip(dst[Y0:Y1, X0:X1].astype(np.float32) + s, 0, 255).astype(np.uint8)

    def add_star(self, dst, spr, cx, cy, gain):
        h, w = spr.shape; x0, y0 = int(cx - w / 2), int(cy - h / 2)
        X0, Y0, X1, Y1 = max(0, x0), max(0, y0), min(self.W, x0 + w), min(self.H, y0 + h)
        if X1 <= X0 or Y1 <= Y0: return
        s = spr[Y0 - y0:Y1 - y0, X0 - x0:X1 - x0, None] * gain
        dst[Y0:Y1, X0:X1] = np.clip(dst[Y0:Y1, X0:X1].astype(np.float32) + s * np.array([200, 235, 255], np.float32), 0, 255).astype(np.uint8)

    def blit_rgba(self, dst, spr, cx, cy, amul, bgr_order=False):
        h, w = spr.shape[:2]; x0, y0 = int(cx - w / 2), int(cy - h / 2)
        X0, Y0, X1, Y1 = max(0, x0), max(0, y0), min(self.W, x0 + w), min(self.H, y0 + h)
        if X1 <= X0 or Y1 <= Y0: return
        s = spr[Y0 - y0:Y1 - y0, X0 - x0:X1 - x0]; a = (s[..., 3:4].astype(np.float32) / 255) * amul
        col = s[..., :3].astype(np.float32) if bgr_order else s[..., [2, 1, 0]].astype(np.float32)
        dst[Y0:Y1, X0:X1] = np.clip(dst[Y0:Y1, X0:X1].astype(np.float32) * (1 - a) + col * a, 0, 255).astype(np.uint8)

    def blit_petal(self, dst, cx, cy, size, ang, amul):
        M = cv2.getRotationMatrix2D((48, 48), ang, size / 96.0)
        sp = cv2.warpAffine(self.pet, M, (96, 96), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0, 0))
        self.blit_rgba(dst, sp, cx, cy, amul, bgr_order=True)

    # --- effects
    def draw_bars(self, comp, i):
        b = self.cfg["bars"]; v = self.bands[i]; nb = v.shape[0]; n = b["count"]; W, H = self.W, self.H
        by0 = max(0, b["baseline"] - int(b["max_up"] + b["min_up"] + 12)); cy = b["baseline"] - by0
        layer = np.zeros((H - by0, W, 3), np.uint8); core = np.zeros_like(layer)
        for j in range(n):
            if b["layout"] == "left_ramp":
                k = min(nb - 1, j); amp = b["min_up"] + b["max_up"] * (v[k] ** 0.95) * (b["ramp_floor"] + (1 - b["ramp_floor"]) * min(1.0, j / b["ramp_len"]))
            else:
                d = abs(j - (n - 1) / 2) / ((n - 1) / 2); k = min(nb - 1, int(d ** 0.9 * (nb - 1)))
                amp = b["min_up"] + b["max_up"] * (v[k] ** 0.95) * ((1 - b["center_boost"]) + b["center_boost"] * (1 - d))
            x = b["x0"] + j * b["spacing"]; up, dn = int(amp), int(amp * b["down_ratio"])
            cv2.line(layer, (x, cy - up), (x, cy + dn), tuple(b["color_bgr"]), b["width"], cv2.LINE_AA)
            cv2.circle(layer, (x, cy - up), max(1, b["width"] // 2), tuple(b["color_bgr"]), -1, cv2.LINE_AA)
            cv2.line(core, (x, cy - up + 2), (x, cy + dn - 2), tuple(b["core_bgr"]), 2, cv2.LINE_AA)
        glow = cv2.GaussianBlur(layer, (0, 0), b["glow_sigma"]); roi = comp[by0:H]
        roi = cv2.add(roi, cv2.convertScaleAbs(glow, alpha=b["glow_gain"])); roi = cv2.add(roi, layer); comp[by0:H] = cv2.add(roi, core)

    def draw_progress(self, comp, t):
        pg = self.cfg["progress"]; px0, py0, px1, py1 = pg["rect"]; xs, xe, ty = pg["track"]; p = min(1.0, t / self.dur)
        roi = comp[py0:py1, px0:px1].copy(); lay = np.zeros_like(roi); cy = ty - py0; xs -= px0; xe -= px0; xc = int(xs + (xe - xs) * p)
        cv2.line(lay, (xc, cy), (xe, cy), (232, 232, 238), 4, cv2.LINE_AA); cv2.circle(lay, (xe, cy), 4, (240, 240, 245), -1, cv2.LINE_AA)
        glow = np.zeros_like(roi)
        if xc > xs:
            cv2.line(lay, (xs, cy), (xc, cy), (80, 50, 255), 6, cv2.LINE_AA); cv2.line(glow, (xs, cy), (xc, cy), (60, 30, 255), 10, cv2.LINE_AA)
        cv2.circle(glow, (xc, cy), pg["knob_radius"] + 2, (40, 30, 255), -1, cv2.LINE_AA)
        glow = cv2.GaussianBlur(glow, (0, 0), 8); roi = cv2.add(roi, cv2.convertScaleAbs(glow, alpha=1.8)); roi = np.where(lay > 0, lay, roi)
        cv2.circle(roi, (xc, cy), pg["knob_radius"], (255, 255, 255), -1, cv2.LINE_AA)
        im = Image.fromarray(roi[..., ::-1]); d = ImageDraw.Draw(im)
        d.text((pg["left_x"] - px0, ty - py0), f"{int(t) // 60:02d}:{int(t) % 60:02d}", font=self.pfont, fill=(255, 255, 255), anchor="lm")
        d.text((pg["right_x"] - px0, ty - py0), self.total, font=self.pfont, fill=(255, 255, 255), anchor="lm")
        comp[py0:py1, px0:px1] = np.array(im)[..., ::-1]

    def draw_ring(self, comp, bass, kick):
        rg = self.cfg["ring"]; RCX, RCY = rg["center"]; RR = rg["radius"]; sz = 300; c = sz // 2; lay = np.zeros((sz, sz, 3), np.uint8)
        cv2.circle(lay, (c, c), RR, (60, 40, 255), 5, cv2.LINE_AA); base = cv2.GaussianBlur(lay, (0, 0), 7); k = kick ** 2; ring = np.zeros_like(lay)
        if k > .05: cv2.circle(ring, (c, c), int(RR + 8 + 46 * (1 - k)), (90, 70, 255), 3, cv2.LINE_AA)
        ring = cv2.GaussianBlur(ring, (0, 0), 2.5); y0, x0 = RCY - c, RCX - c
        roi = comp[y0:y0 + sz, x0:x0 + sz]; roi = cv2.add(roi, cv2.convertScaleAbs(base, alpha=0.2 + 1.3 * bass))
        comp[y0:y0 + sz, x0:x0 + sz] = cv2.add(roi, cv2.convertScaleAbs(ring, alpha=1.6 * k))

    def event_env(self, t):
        fl = pu = 0.0; ev = self.cfg["events"]; z = self.cfg["zoom"]
        for te, st in self.events:
            dt = t - te
            if 0 <= dt < 0.5: fl = max(fl, st * max(0.0, 1 - dt / 0.22) * ev["flash"])
            if dt >= 0: pu = max(pu, st * z["event_punch"] * math.exp(-dt * 6))
        return fl, pu

    def render(self, fi):
        c = self.cfg; W, H = self.W, self.H; t = fi / self.fps; i = min(fi, self.nf - 1)
        bass, kick = float(self.bass[i]), float(self.kick[i]); comp = self.plate.copy()
        tg = c["title_glow"]
        if tg["enabled"]:
            x0, y0, x1, y1 = tg["region"]
            comp[y0:y1, x0:x1] = cv2.add(comp[y0:y1, x0:x1], cv2.convertScaleAbs(self.gl, alpha=tg["base"] + tg["bass"] * bass))
        for h in c["halos"]: self.add_glow(comp, *h["center"], h["radius"], h["color_bgr"], h["base"] + h["bass"] * bass)
        for h in c["flicker"]:
            fl = 0.8 + 0.2 * math.sin(t * 11.0) * math.sin(t * 7.3); self.add_glow(comp, *h["center"], h["radius"], h["color_bgr"], h["base"] * fl + h["bass"] * bass)
        if c["glints"]["enabled"]:
            for gl in self.glint:
                tw = max(0.0, math.sin(t / gl["per"] * 6.283 + gl["ph"])) ** 3
                if tw > .05:
                    y, x, L = int(gl["y"]), int(gl["x"]), min(gl["L"], W - int(gl["x"]))
                    sl = comp[y - 1:y + 2, x:x + L].astype(np.int32) + (np.array([170, 225, 255]) * tw * (0.6 + 0.6 * bass)).astype(np.int32)
                    comp[y - 1:y + 2, x:x + L] = np.clip(sl, 0, 255).astype(np.uint8)
        if c["fireflies"]["enabled"]:
            for f in self.fire:
                x = f["bx"] + 30 * math.sin(t * f["sp"] + f["ph"]); y = f["by"] + 22 * math.cos(t * f["sp"] * .8 + f["ph"] * 1.3)
                tw = 0.35 + 0.65 * (0.5 + 0.5 * math.sin(t * f["tw"] + f["ph"] * 2)); self.add_glow(comp, x, y, 16, (90, 200, 255), tw * (0.55 + 0.45 * bass))
        if c["bars"]["enabled"]: self.draw_bars(comp, i)
        if c["progress"]["enabled"]: self.draw_progress(comp, t)
        if c["ring"]["enabled"]: self.draw_ring(comp, bass, kick)
        if c["hearts"]["enabled"]:
            for h in self.hearts:
                T = (H + 160) / h["sp"]; age = (t + h["off"]) % T; y = H + 10 - h["sp"] * age; x = h["x"] + h["amp"] * math.sin(age * h["fq"] * 2 + h["ph"])
                a = min(1.0, age / .9, max(0.0, (y + 30) / 260.0)) * h["al"] * (0.9 + 0.2 * bass)
                if a > .02: self.blit_rgba(comp, self.hsp[h["sz"]], x, y, a)
        if c["sparkles"]["enabled"]:
            for s in self.sparks:
                tw = max(0.0, math.sin((t / s["per"]) * 6.283 + s["ph"])) ** 3
                if tw > .03: self.add_star(comp, self.stars[s["sz"]], s["x"], s["y"], tw * (0.55 + 0.6 * bass))
        if c["petals"]["enabled"]:
            for p in self.petals:
                T = (H + 160) / p["sp"]; age = (t + p["off"]) % T; y = -80 + p["sp"] * age
                x = p["x0"] + p["wind"] * age + p["amp"] * math.sin(age * p["fq"] * 2 + p["ph"])
                if -80 < x < W + 80: self.blit_petal(comp, x, y, p["size"], p["rot"] * age + p["ph"] * 30, p["al"])
        for te, st in self.events:
            age = t - te
            if 0 <= age < 3.6:
                for b in self.burst[: int(len(self.burst) * st)]:
                    if age < b["life"]:
                        x = W / 2 + math.cos(b["ang"]) * b["sp"] * age * 0.8 - 15 * age * age
                        y = H - 20 + math.sin(b["ang"]) * b["sp"] * age + 130 * age * age
                        self.blit_petal(comp, x, y, b["size"], b["rot"] * age, max(0.0, 1 - age / b["life"]) * .95)
        fl, pu = self.event_env(t); z = c["zoom"]
        S = 1.0 + z["max"] * (t / self.dur) + z["punch"] * (kick ** 2) + pu
        cw, ch = int(W / S), int(H / S); cx = z["anchor"][0] + z["drift"] * math.sin(t * .05); cy = z["anchor"][1]
        left = int(min(max(cx - cw / 2, 0), W - cw)); top = int(min(max(cy - ch / 2, 0), H - ch))
        out = cv2.resize(comp[top:top + ch, left:left + cw], (W, H), interpolation=cv2.INTER_LINEAR)
        if fl > 0.01: out = cv2.addWeighted(out, 1 - fl, np.full_like(out, 255), fl, 0)
        f = 1.0; fd = c["fade"]
        if t < fd["in"]: f = t / fd["in"]
        if t > self.dur - fd["out"]: f = max(0.0, (self.dur - t) / fd["out"])
        return cv2.convertScaleAbs(out, alpha=f) if f < 1.0 else out

# ---------------------------------------------------------------- commands
def run(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode: sys.exit(f"command failed: {' '.join(cmd[:3])}...\n{r.stderr[-800:]}")
    return r.stdout

def render_chunk(R, a, b, path):
    W, H = R.W, R.H; tmp = path + ".part.mp4"
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", str(R.fps), "-i", "-",
           "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p", "-g", "60", tmp]
    pr = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for fi in range(a, b): pr.stdin.write(R.render(fi).tobytes())
    pr.stdin.close(); pr.wait()
    if pr.returncode: sys.exit("ffmpeg encode failed")
    os.replace(tmp, path)

def cmd_test(a):
    R = Renderer(a.config, a.features, a.plate); ims = [cv2.resize(R.render(int(t * R.fps)), (640, 360), interpolation=cv2.INTER_AREA) for t in a.times]
    if len(ims) % 2: ims.append(np.zeros_like(ims[0]))
    cv2.imwrite(a.out, np.vstack([np.hstack(ims[k:k + 2]) for k in range(0, len(ims), 2)])); print("wrote", a.out)

def cmd_build(a):
    t0 = time.time(); out = a.outdir; os.makedirs(os.path.join(out, "chunks"), exist_ok=True)
    feat = os.path.join(out, "features.npz"); plate = os.path.join(out, "plate.png")
    if not os.path.exists(feat): print(run([sys.executable, os.path.join(HERE, "analyze_audio.py"), "--audio", a.audio, "--out", feat]))
    if not os.path.exists(plate): print(run([sys.executable, os.path.join(HERE, "make_plate.py"), "--image", a.image, "--config", a.config, "--out", plate, "--preview-dir", out]))
    R = Renderer(a.config, feat, plate); total = a.max_frames if a.max_frames else int(R.dur * R.fps)
    ranges = [(s, min(total, s + a.chunk)) for s in range(0, total, a.chunk)]; done = 0
    for s, e in ranges:
        p = os.path.join(out, "chunks", f"c_{s:06d}.mp4")
        if os.path.exists(p): done += 1; continue
        if time.time() - t0 > a.budget:
            print(f"PARTIAL: {done}/{len(ranges)} chunks done. Run the SAME command again to continue (finished chunks are kept)."); return
        render_chunk(R, s, e, p); done += 1; print(f"chunk {s}-{e} done ({time.time() - t0:.0f}s)", flush=True)
    lst = os.path.join(out, "chunks.txt")
    open(lst, "w").write("".join(f"file '{os.path.abspath(os.path.join(out, 'chunks', f'c_{s:06d}.mp4'))}'\n" for s, _ in ranges))
    vo = os.path.join(out, "video_only.mp4"); run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", lst, "-c", "copy", vo])
    name = a.name or R.cfg.get("name", "music_video"); hq = os.path.join(out, f"{name}_HQ.mp4")
    tcut = ["-t", f"{total / R.fps:.3f}"] if a.max_frames else ["-shortest"]
    run(["ffmpeg", "-y", "-loglevel", "error", "-i", vo, "-i", a.audio, "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac", "-b:a", "320k",
         "-ar", "48000", "-movflags", "+faststart", *tcut, hq])
    print("HQ file:", hq)
    if a.small:
        sm = os.path.join(out, f"{name}_1080p.mp4")
        run(["ffmpeg", "-y", "-loglevel", "error", "-i", vo, "-i", a.audio, "-map", "0:v", "-map", "1:a", "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
             "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "320k", "-ar", "48000", "-movflags", "+faststart", *tcut, sm]); print("small file:", sm)
    print("DONE")

def main():
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    t = sp.add_parser("test"); t.add_argument("--config", required=True); t.add_argument("--features", required=True); t.add_argument("--plate", required=True)
    t.add_argument("--times", type=float, nargs="+", required=True); t.add_argument("--out", default="sheet.png")
    b = sp.add_parser("build"); b.add_argument("--config", required=True); b.add_argument("--image", required=True); b.add_argument("--audio", required=True)
    b.add_argument("--outdir", required=True); b.add_argument("--chunk", type=int, default=900); b.add_argument("--budget", type=float, default=240)
    b.add_argument("--max-frames", type=int, default=0); b.add_argument("--small", action="store_true"); b.add_argument("--name", default="")
    a = ap.parse_args(); cmd_test(a) if a.cmd == "test" else cmd_build(a)

if __name__ == "__main__":
    main()
