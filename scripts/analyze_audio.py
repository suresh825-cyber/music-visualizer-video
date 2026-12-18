#!/usr/bin/env python3
"""Audio -> per-frame features (spectrum bands, bass envelope, kick envelope, entry time, drop times).

usage: analyze_audio.py --audio song.wav --out features.npz [--fps 30] [--bands 62]
Needs: ffmpeg, numpy.
"""
import argparse, json, subprocess, sys
import numpy as np

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--fps", type=int, default=30); ap.add_argument("--bands", type=int, default=62)
    a = ap.parse_args()
    SR, FPS, NB = 22050, a.fps, a.bands
    raw = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", a.audio, "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"],
                         capture_output=True).stdout
    x = np.frombuffer(raw, np.float32)
    if len(x) < SR: sys.exit("audio too short or unreadable")
    dur = len(x) / SR; N = int(dur * FPS) + 1
    win = np.hanning(2048).astype(np.float32)
    edges = np.geomspace(70, 10500, NB + 1)               # must stay below Nyquist (11025 Hz at 22050)
    fr = np.fft.rfftfreq(2048, 1 / SR)
    idx = []
    for i in range(NB):
        lo = int(np.searchsorted(fr, edges[i])); hi = max(int(np.searchsorted(fr, edges[i + 1])), lo + 1); idx.append((lo, hi))
    bl, bh = int(np.searchsorted(fr, 45)), int(np.searchsorted(fr, 170))
    L = np.zeros((N, NB), np.float32); E = np.zeros(N, np.float32)
    pad = np.pad(x, (1024, 1024))
    for i in range(N):
        c = int(i / FPS * SR) + 1024; seg = pad[c - 1024:c + 1024]
        if len(seg) < 2048: seg = np.pad(seg, (0, 2048 - len(seg)))
        m = np.abs(np.fft.rfft(seg * win)) / 1024
        L[i] = [np.log1p(m[lo:hi].mean() * 60) for lo, hi in idx]; E[i] = m[bl:bh].mean()
    lo_p, hi_p = np.percentile(L, 10, axis=0), np.percentile(L, 97, axis=0)
    V = np.clip((L - lo_p) / (hi_p - lo_p + 1e-6), 0, 1) ** 1.25
    S = np.zeros_like(V)
    for i in range(N): S[i] = np.maximum(V[i], S[i - 1] * 0.80 if i else 0)
    S = 0.5 * S + 0.5 * np.maximum(V, S)
    en = np.clip(E / (np.percentile(E, 95) + 1e-9), 0, 1.2)
    bass = np.zeros(N, np.float32); kick = np.zeros(N, np.float32)
    for i in range(N):
        bass[i] = max(en[i], bass[i - 1] * 0.86 if i else 0)
        fl = max(0, en[i] - (en[i - 1] if i else 0)); kick[i] = min(1, max(fl * 3.0, kick[i - 1] * 0.86 if i else 0))
    # ---- timeline events from the loudness envelope (0.25 s hop) ----
    hop = int(SR * 0.25)
    rms = np.array([np.sqrt(np.mean(x[i:i + hop] ** 2)) for i in range(0, len(x) - hop, hop)])
    t = np.arange(len(rms)) * 0.25
    entry = -1.0
    sm8 = np.convolve(rms, np.ones(8) / 8, mode="same"); thr = 0.8 * float(np.median(sm8[sm8 > 0]))
    if len(sm8) and sm8[0] < thr: entry = float(t[int(np.argmax(sm8 > thr))])          # first time the track gets loud
    if entry < 4.0: entry = -1.0                                                       # -1 = no real quiet intro (ignore fade-ins)
    sm4 = np.convolve(rms, np.ones(4) / 4, mode="same"); w = 16; drops = []
    ratio = np.zeros(len(sm4))
    for i in range(w, len(sm4) - w): ratio[i] = sm4[i:i + w].mean() / (sm4[i - w:i].mean() + 1e-6)
    cand = [i for i in range(w, len(sm4) - w) if ratio[i] > 1.45 and sm4[i:i + w].mean() > np.percentile(sm4, 55)]
    for i in sorted(cand, key=lambda i: -ratio[i]):
        if all(abs(t[i] - d) > 14 for d in drops): drops.append(float(t[i]))
    drops = sorted(drops)[:6]
    np.savez(a.out, bands=S.astype(np.float32), bass=np.clip(bass, 0, 1), kick=kick, dur=np.float32(dur),
             drops=np.array(drops, np.float32), entry=np.float32(entry))
    print(json.dumps({"duration_s": round(dur, 2), "frames": N, "entry_s": round(entry, 2), "drops_s": [round(d, 1) for d in drops],
                      "loudness_by_10s": [round(float(sm4[(t >= k * 10) & (t < (k + 1) * 10)].mean()), 3) for k in range(int(t[-1] // 10) + 1)]}))

if __name__ == "__main__":
    main()
