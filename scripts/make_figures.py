#!/usr/bin/env python3
"""Draw the write-up's three figures as SVG from the final benches (no plotting library needed).

  fig1-shapes.svg    us per MoE layer call at the five benchmark chunks: stock, best other FlashInfer backend,
                     tuned Triton, K14c (mean of the runs' medians, p10-p90 whiskers over runs), rung-3 byte floor
  fig2-roofline.svg  roofline of the card (431.9 TFLOP/s mma.sync, 1,470 GB/s mixed DRAM) with FC1 / FC2
                     intensities at 7,646 tokens and each implementation's useful TFLOP/s at the layer's intensity
  fig3-ladder.svg    us at 7,646 tokens for every milestone K0 -> K14c, with stock, tuned Triton and the floor

Figures 1 and 2 use final-K14c-20261222. Figure 3 takes K0 to the repacked K14a from ladder-20261222, and the rest
from final-K14c-20261222. Both folders were measured on the same GPU on the same day.

Usage: scripts/make_figures.py [results/prefill/final-K14c-20261222] [figures]
PNG for sharing: rsvg-convert -z 2 figures/fig1-shapes.svg -o figures/fig1-shapes.png
"""
import glob
import json
import os
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results" / "prefill" / "final-K14c-20261222"
STEPS = ROOT / "results" / "prefill" / "ladder-20261222"
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "figures"

# Light-mode chart tokens (static images: one mode). Categorical order validated adjacent-pairs (CVD dE >= 8,
# normal-vision dE >= 15); orange and aqua are under 3:1 on white, so every series also has a legend entry or label.
SURF, INK, INK2, GRID, AXIS = "#ffffff", "#191919", "#666666", "#e7e7e7", "#c2c2c2"
C_STOCK, C_FI, C_TRITON, C_K14C = "#f47230", "#6a4ce2", "#00b894", "#257de0"
FONT = "system-ui, -apple-system, 'Segoe UI', Helvetica, Arial, sans-serif"
W, H = 1200, 675
GPU = "RTX PRO 6000 Blackwell Server Edition"

SHAPES = "01234"
SHAPE_LABEL = ["2,048 tokens", "4,096 tokens", "7,646 tokens", "8,192 tokens", "7,646 tokens, skewed"]
K14C = "K14c_prefill_given_layout"
K14A_REPACKED = "K14a_prefill_skip_padding_rows"
K14A = "K14a_prefill_given_layout"
FI_NAMES = {"fi_cutile": "cuTile", "fi_cutile_tuned": "cuTile", "fi_frost": "Frost", "fi_frost_tuned": "Frost",
            "fi_cutlass": "CUTLASS layer", "fi_cutlass_tuned": "CUTLASS layer", "flashinfer_autotuned": "CUTLASS autotuned"}
MILESTONES = ["K0_prefill_plain", "K1_prefill_stages3", "K2_prefill_8warps", "K3a_prefill_two_class_tiles",
              "K4a_prefill_last_arriver_sum", "K5a_prefill_packed_slot_stores", "K6a_prefill_fc1_mbarrier",
              "K7b_prefill_parallel_route", "K8a_prefill_fc2_mbarrier", "K9b_prefill_fc1_fc2_overlap",
              "K10a_prefill_weight_repack", "K12a_prefill_fc2_256_threads", K14A_REPACKED, K14A, K14C]
PEAK_TFLOPS, DRAM_GBPS = 431.9, 1470.0


def read(folder):
    d = {}
    for f in glob.glob(str(folder / "r*-*.jsonl")):
        for line in open(f):
            r = json.loads(line)
            n = os.path.basename(r["impl"][5:])[:-3] if r["impl"].startswith("file:") else r["impl"]
            d.setdefault((n, r["shape"]), []).append(r)
    return d


def med(d, n, s):
    return st.mean(x["us_median"] for x in d[(n, s)])


def fmt(v):
    return f"{v:,.0f}"


class Svg:
    def __init__(self, title, subtitle, source):
        self.p = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
                  f'font-family="{FONT}" role="img" aria-label="{esc(title)}">',
                  f'<title>{esc(title)}</title>', f'<rect width="{W}" height="{H}" fill="{SURF}"/>']
        self.text(40, 46, title, 22, INK, weight=600)
        self.text(40, 74, subtitle, 14, INK2)
        self.text(40, H - 20, source, 12, INK2)

    def add(self, s):
        self.p.append(s)

    def text(self, x, y, s, size=13, fill=INK, anchor="start", weight=400, extra="", halo=False):
        if halo:
            extra += f' stroke="{SURF}" stroke-width="5" stroke-linejoin="round" paint-order="stroke"'
        self.add(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" text-anchor="{anchor}" '
                 f'font-weight="{weight}" {extra}>{esc(s)}</text>')

    def line(self, x1, y1, x2, y2, stroke, width=1, dash=None):
        da = f' stroke-dasharray="{dash}"' if dash else ""
        self.add(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{stroke}" '
                 f'stroke-width="{width}"{da}/>')

    def bar(self, x, w, y_top, y_base, fill, r=4):
        """Column with a 4px rounded data end and a square baseline."""
        h = y_base - y_top
        r = min(r, h, w / 2)
        self.add(f'<path d="M{x:.1f},{y_base:.1f} V{y_top + r:.1f} Q{x:.1f},{y_top:.1f} {x + r:.1f},{y_top:.1f} '
                 f'H{x + w - r:.1f} Q{x + w:.1f},{y_top:.1f} {x + w:.1f},{y_top + r:.1f} V{y_base:.1f} Z" '
                 f'fill="{fill}"/>')

    def swatch(self, x, y, fill, label, dashed=False):
        if dashed:
            self.line(x, y - 4, x + 18, y - 4, INK2, 1.5, "6 4")
        else:
            self.add(f'<rect x="{x}" y="{y - 10}" width="12" height="12" rx="2" fill="{fill}"/>')
        self.text(x + (24 if dashed else 18), y, label, 13, INK)
        return x + (24 if dashed else 18) + 7.2 * len(label) + 26

    def save(self, name):
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / name).write_text("\n".join(self.p + ["</svg>"]) + "\n")
        print("wrote", OUT / name)


def esc(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace("'", "&apos;")


def y_axis(svg, x0, x1, ytop, ybase, vmax, step, label, fmt_tick=fmt):
    v = 0
    while v <= vmax + 1e-9:
        y = ybase - (ybase - ytop) * v / vmax
        svg.line(x0, y, x1, y, AXIS if v == 0 else GRID, 1)
        svg.text(x0 - 10, y + 4, fmt_tick(v), 12, INK2, "end", extra='font-variant-numeric="tabular-nums"')
        v += step
    svg.text(x0 - 62, (ytop + ybase) / 2, label, 13, INK2, "middle",
             extra=f'transform="rotate(-90 {x0 - 62:.1f} {(ytop + ybase) / 2:.1f})"')


def fig1(d):
    svg = Svg(f"One MoE layer call, Qwen4-35B-A3B prefill, {GPU}",
              f"BF16, 256 experts, top-8, real routing. Mean of 6 runs, each the median of 50 timed replays. Whiskers: p10–p90. SM clock locked at 2,250 MHz.",
              f"Source: {SRC.name}/. Lower is better.")
    x0, x1, ytop, ybase = 110, W - 40, 150, H - 128
    vmax = 2500
    y = lambda v: ybase - (ybase - ytop) * v / vmax
    y_axis(svg, x0, x1, ytop, ybase, vmax, 500, "µs per call")
    lx = svg.swatch(x0, 112, C_STOCK, "FlashInfer CUTLASS (stock, vLLM default)")
    lx = svg.swatch(lx, 112, C_FI, "Best other FlashInfer backend")
    lx = svg.swatch(lx, 112, C_TRITON, "vLLM Triton, tuned tiles")
    lx = svg.swatch(lx, 112, C_K14C, "K14c (this work)")
    svg.swatch(lx, 112, None, "Byte floor", dashed=True)
    gw = (x1 - x0) / 5
    bw, gap = 24, 2
    for i, s in enumerate(SHAPES):
        fi = min((med(d, n, s), n) for n in FI_NAMES if (n, s) in d)[1]
        series = [("flashinfer_vllm", C_STOCK), (fi, C_FI), ("vllm_triton_tuned", C_TRITON), (K14C, C_K14C)]
        cx = x0 + gw * (i + 0.5)
        left = cx - (4 * bw + 3 * gap) / 2
        for j, (n, c) in enumerate(series):
            v = med(d, n, s)
            bx = left + j * (bw + gap)
            svg.bar(bx, bw, y(v), ybase, c)
            p10, p90 = min(x["us_p10"] for x in d[(n, s)]), max(x["us_p90"] for x in d[(n, s)])
            svg.line(bx + bw / 2, y(p90), bx + bw / 2, y(p10), INK, 1)
            svg.line(bx + bw / 2 - 4, y(p90), bx + bw / 2 + 4, y(p90), INK, 1)
            svg.line(bx + bw / 2 - 4, y(p10), bx + bw / 2 + 4, y(p10), INK, 1)
        fl = d[("flashinfer_vllm", s)][0]["floor_rung3_us"]
        svg.line(left - 12, y(fl), left + 4 * bw + 3 * gap + 12, y(fl), INK2, 1.5, "6 4")
        sp = med(d, "flashinfer_vllm", s) / med(d, K14C, s)
        svg.text(cx, ybase + 24, SHAPE_LABEL[i], 13, INK, "middle")
        svg.text(cx, ybase + 44, f"K14c {sp:.2f}× faster than stock", 14, INK, "middle", 600)
        svg.text(cx, ybase + 62, f"best other FlashInfer: {FI_NAMES[fi]}", 12, INK2, "middle")
    svg.save("fig1-shapes.svg")


def fig2(d):
    n_tok, topk, Hd, I = 7646, 8, 2048, 512
    rows = n_tok * topk
    f1, f2 = 2 * rows * Hd * 2 * I, 2 * rows * I * Hd
    floor_bytes = d[("flashinfer_vllm", "2")][0]["floor_rung3_us"] * 1e-6 * DRAM_GBPS * 1e9
    ai = (f1 + f2) / floor_bytes
    ridge = PEAK_TFLOPS * 1e3 / DRAM_GBPS
    svg = Svg(f"Roofline, {GPU} at 2,250 MHz",
              f"Peaks measured on this card: {PEAK_TFLOPS} TFLOP/s dense BF16 mma.sync, {DRAM_GBPS:,.0f} GB/s mixed "
              f"DRAM read+write. Ridge at {ridge:.0f} FLOP per byte.",
              f"Points: one MoE layer at 7,646 tokens, useful FLOPs ({(f1 + f2) / 1e9:.1f} G) ÷ median time, placed at the "
              f"layer's floor intensity ({(f1 + f2) / 1e9:.1f} GFLOP ÷ {floor_bytes / 1e9:.2f} GB). Source: {SRC.name}/.")
    x0, x1, ytop, ybase = 110, W - 60, 120, H - 90
    xmax, ymax = 600, 500
    X = lambda v: x0 + (x1 - x0) * v / xmax
    Y = lambda v: ybase - (ybase - ytop) * v / ymax
    y_axis(svg, x0, x1, ytop, ybase, ymax, 100, "TFLOP/s")
    for v in range(0, xmax + 1, 100):
        svg.text(X(v), ybase + 22, fmt(v), 12, INK2, "middle", extra='font-variant-numeric="tabular-nums"')
    svg.text((x0 + x1) / 2, ybase + 46, "Arithmetic intensity (FLOP per byte of DRAM traffic)", 13, INK2, "middle")
    # roof
    svg.add(f'<polyline points="{X(0):.1f},{Y(0):.1f} {X(ridge):.1f},{Y(PEAK_TFLOPS):.1f} {X(xmax):.1f},'
            f'{Y(PEAK_TFLOPS):.1f}" fill="none" stroke="{INK}" stroke-width="2" stroke-linejoin="round"/>')
    svg.text(X(xmax), Y(PEAK_TFLOPS) - 10, f"{PEAK_TFLOPS} TFLOP/s", 13, INK, "end")
    import math
    ang = math.degrees(math.atan2(Y(0) - Y(PEAK_TFLOPS), X(ridge) - X(0)))
    svg.text(X(95), Y(DRAM_GBPS * 95 / 1e3) - 10, f"{DRAM_GBPS:,.0f} GB/s", 13, INK, "middle",
             extra=f'transform="rotate(-{ang:.1f} {X(95):.1f} {Y(DRAM_GBPS * 95 / 1e3) - 10:.1f})"')
    # FC1, FC2 and ridge intensities
    fc1_ai, fc2_ai = 256.56e9 / 0.966e9, 128.28e9 / 0.531e9
    for v, name, dy in [(fc2_ai, f"FC2 {fc2_ai:.0f}", 0), (fc1_ai, f"FC1 {fc1_ai:.0f}", 0),
                        (ridge, f"ridge {ridge:.0f}", 0)]:
        svg.line(X(v), ybase, X(v), Y(min(PEAK_TFLOPS, DRAM_GBPS * v / 1e3)), INK2, 1, "2 3")
    svg.text(X(fc2_ai) - 6, Y(40), f"FC2 {fc2_ai:.0f}", 12, INK2, "end", halo=True)
    svg.text(X(fc1_ai) + 5, Y(40), f"FC1 {fc1_ai:.0f}", 12, INK2, "start", halo=True)
    svg.text(X(ridge) + 6, Y(80), f"ridge {ridge:.0f}", 12, INK2, "start", halo=True)
    # measured points at the layer's intensity
    roof_at = DRAM_GBPS * ai / 1e3
    pts = [("flashinfer_vllm", C_STOCK, "Stock (FlashInfer CUTLASS)"), ("vllm_triton_tuned", C_TRITON, "Tuned Triton"),
           (K14C, C_K14C, "K14c")]
    for n, c, name in pts:
        tf = (f1 + f2) / (med(d, n, "2") * 1e-6) / 1e12
        svg.add(f'<circle cx="{X(ai):.1f}" cy="{Y(tf):.1f}" r="6" fill="{c}" stroke="{SURF}" stroke-width="2"/>')
        big = n == K14C
        lab = f"{name} {tf:.0f} TFLOP/s" + (f", {100 * tf / roof_at:.0f}% of the roof at this intensity" if big else "")
        dy = {"vllm_triton_tuned": -4, "flashinfer_vllm": 12}.get(n, 5)
        svg.text(X(ai) + 14, Y(tf) + dy, lab, 13, INK, weight=600 if big else 400, halo=True)
    svg.add(f'<circle cx="{X(ai):.1f}" cy="{Y(roof_at):.1f}" r="4" fill="{SURF}" stroke="{INK}" stroke-width="1.5"/>')
    svg.text(X(ai) - 10, Y(roof_at) + 4, f"roof at {ai:.0f} FLOP/B: {roof_at:.0f}", 12, INK2, "end", halo=True)
    svg.save("fig2-roofline.svg")


def fig3(d):
    stock, trit = med(d, "flashinfer_vllm", "2"), med(d, "vllm_triton_tuned", "2")
    fl = d[("flashinfer_vllm", "2")][0]["floor_rung3_us"]
    svg = Svg(f"The kernel ladder at 7,646 tokens, {GPU}",
              f"Each milestone changes one lever. Mean of 6 runs, each the median of 50 timed replays. Whiskers: p10–p90. SM clock locked at 2,250 MHz.",
              f"Every K11 and K13 candidate failed. K10a, K12a and the first K14a use a repacked copy of the weights. "
              f"Source: {STEPS.name}/, {SRC.name}/.")
    x0, x1, ytop, ybase = 110, W - 190, 110, H - 90
    vmax = 2600
    y = lambda v: ybase - (ybase - ytop) * v / vmax
    y_axis(svg, x0, x1, ytop, ybase, vmax, 500, "µs per call")
    gw = (x1 - x0) / len(MILESTONES)
    for name, v, lab in [(stock, stock, "Stock"), (trit, trit, "Tuned Triton"), (fl, fl, "Byte floor")]:
        svg.line(x0, y(v), x1, y(v), INK2, 1.5, "6 4")
        svg.text(x1 + 10, y(v) + 4, f"{lab} {fmt(v)}", 13, INK)
    for i, n in enumerate(MILESTONES):
        v = med(d, n, "2")
        cx = x0 + gw * (i + 0.5)
        svg.bar(cx - 12, 24, y(v), ybase, C_K14C)
        p10, p90 = min(x["us_p10"] for x in d[(n, "2")]), max(x["us_p90"] for x in d[(n, "2")])
        svg.line(cx, y(p90), cx, y(p10), INK, 1)
        svg.line(cx - 4, y(p90), cx + 4, y(p90), INK, 1)
        svg.line(cx - 4, y(p10), cx + 4, y(p10), INK, 1)
        svg.text(cx, ybase + 22, n.split("_")[0], 13, INK, "middle", 600 if n == K14C else 400)
        if n in (K14A_REPACKED, K14A, K14C):
            svg.text(cx, ybase + 38, "repacked" if n == K14A_REPACKED else "in place", 12, INK2, "middle")
        if n in (MILESTONES[0], K14C):
            svg.text(cx, y(max(v, p90)) - 10, fmt(v), 13, INK, "middle", 600)
    svg.save("fig3-ladder.svg")


if __name__ == "__main__":
    data = read(SRC)
    fig1(data)
    fig2(data)
    fig3({**read(STEPS), **data})
