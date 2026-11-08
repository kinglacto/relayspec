"""RelaySpec overview figure, v3: sized for a 5.5-inch ICLR text column.

Designed at 11 x 9 in and meant to be included at \\textwidth (scale 0.5),
so a 12 pt label here prints at about 6 pt in the paper.
"""
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle, Rectangle, Ellipse

plt.rcParams.update({"font.family": ["FreeSans", "DejaVu Sans"], "mathtext.fontset": "cm",
                     "pdf.fonttype": 42})

INK = "#1F2A37"; MUTED = "#4F5A68"
BLUE_F, BLUE_E = "#E4EDF8", "#3A6AA8"
ORG_F, ORG_E = "#FFE7CF", "#E0761A"
TEAL_F, TEAL_E = "#E2F3EF", "#2A8C79"
RED = "#C0392B"; GREEN = "#2E9D5B"
GRAY_F, GRAY_E = "#F1F2F4", "#9AA3AE"
PURP_F, PURP_E = "#EFE6F8", "#7B4FB0"
TXT_F, TXT_E, TXT_INK = "#F4F1EA", "#8A7F6B", "#5E5443"
PANEL = "#FAFBFC"
DASH = (0, (4, 2.5))

# font sizes (design pt; printed size is about half)
F_PANEL, F_STEP, F_LAB, F_SMALL, F_TINY, F_MATH = 14.5, 12.0, 11.5, 10.5, 9.5, 13.0

W, H = 110, 90
fig = plt.figure(figsize=(W / 10, H / 10))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
rng = np.random.default_rng(7)
BOXES, ARROWS, CIRCLES = [], [], []


def box(x, y, w, h, fc, ec, txt="", fs=F_LAB, lw=1.4, r=0.5, color=INK, weight="normal",
        ls="-", z=2, check=True):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                fc=fc, ec=ec, lw=lw, ls=ls, zorder=z))
    if check:
        BOXES.append((x, y, w, h))
    if txt:
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=fs, color=color,
                weight=weight, zorder=z + 1, linespacing=1.15)


def arrow(p, q, color=INK, lw=1.3, ls="-", ms=10, z=4):
    a = FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=ms, color=color, lw=lw, ls=ls,
                        zorder=z, shrinkA=0, shrinkB=0)
    ax.add_patch(a); ARROWS.append(a)


def dashed_arrow(p, q, color=ORG_E, lw=1.5, head=1.3, ms=10):
    """Dashed shaft with a solid arrowhead (dashes are not applied to the head)."""
    (x0, y0), (x1, y1) = p, q
    d = np.array([x1 - x0, y1 - y0]); L = np.linalg.norm(d); u = d / L
    xm, ym = x1 - u[0] * head, y1 - u[1] * head
    ax.plot([x0, xm], [y0, ym], color=color, lw=lw, ls=DASH, zorder=4, solid_capstyle="butt")
    arrow((xm, ym), (x1, y1), color=color, lw=lw, ms=ms)


def T(x, y, s, fs=F_LAB, color=INK, ha="center", va="center", weight="normal", z=8, rot=0):
    return ax.text(x, y, s, fontsize=fs, color=color, ha=ha, va=va, weight=weight, zorder=z,
                   linespacing=1.15, rotation=rot)


def numdot(x, y, n, col, r=1.05):
    ax.add_patch(Circle((x, y), r, fc=col, ec="none", zorder=6))
    T(x, y - 0.03, str(n), fs=10.5, color="white", weight="bold", va="center_baseline", z=7)


def step_title(x, y, n, s, col, fs=F_STEP):
    numdot(x + 1.05, y, n, col)
    T(x + 2.8, y, s, fs=fs, ha="left", weight="bold", color=col)


def mark(x, y, ok, r=1.2):
    col = GREEN if ok else RED
    ax.add_patch(Circle((x, y), r, fc="white", ec=col, lw=1.4, zorder=9))
    CIRCLES.append((x, y, r))
    T(x, y - 0.03, "✓" if ok else "✗", fs=11, color=col, weight="bold",
      va="center_baseline", z=10)


CMAP = {"a": ("#DCE6F5", BLUE_E), "m": ("#FFFFFF", "#9AA3AE"), "ok": ("#DFF3E6", GREEN),
        "x": ("#F9E0DD", RED), "fix": ("#DCE6F5", BLUE_E), "n": ("#F6F6F6", "#CDD2D8"),
        "d": ("#FFF1E2", ORG_E), "t": ("#FFFFFF", TEAL_E)}


def tokens(x, y, states, s=1.9, gap=0.25, labels=None, fs=F_TINY):
    for k, st in enumerate(states):
        fc, ec = CMAP[st]
        xx = x + k * (s + gap)
        ax.add_patch(FancyBboxPatch((xx, y), s, s, boxstyle="round,pad=0,rounding_size=0.25",
                                    fc=fc, ec=ec, lw=1.0, zorder=5))
        if labels and labels[k]:
            T(xx + s / 2, y + s / 2, labels[k], fs=fs, color=ec, weight="bold", z=7)


def panel(x, y, w, h, letter, title):
    box(x, y, w, h, PANEL, "#D5DAE1", lw=1.0, r=1.2, z=0)
    ax.add_patch(Circle((x + 2.4, y + h - 2.4), 1.35, fc=INK, ec="none", zorder=3))
    T(x + 2.4, y + h - 2.43, letter, fs=12, color="white", weight="bold", va="center_baseline")
    T(x + 4.6, y + h - 2.4, title, fs=F_PANEL, ha="left", weight="bold")


def net(x, y, w, h, fc, ec, label, nl=3, lab_fs=F_LAB, bar_label=None, bar_fs=F_TINY, snow=True):
    box(x, y, w, h, fc, ec, lw=1.5)
    T(x + w / 2, y + h - 1.4, label, fs=lab_fs, weight="bold")
    if snow:
        T(x + w - 0.75, y + h - 0.75, "❄", fs=8, color=ec)
    top, bot = y + h - 2.7, y + 0.6
    step = (top - bot) / nl
    for k in range(nl):
        yy = bot + k * step + 0.15 * step
        ax.add_patch(FancyBboxPatch((x + 0.8, yy), w - 1.6, step * 0.7,
                                    boxstyle="round,pad=0,rounding_size=0.2",
                                    fc="white", ec=ec, lw=0.8, zorder=3))
        if bar_label:
            T(x + w / 2, yy + step * 0.35, bar_label, fs=bar_fs, color=ec)


def text_chip(x, y, w, h, label="text\nblock", nlines=3, fs=F_SMALL):
    box(x, y, w, h, TXT_F, TXT_E, lw=1.3, r=0.4)
    T(x + w / 2, y + h - 1.9, label, fs=fs, weight="bold", color=TXT_INK)
    for k, yy in enumerate(np.linspace(y + h - 4.4, y + 0.9, nlines)):
        ax.plot([x + 0.7, x + w - 0.7 - (0.8 if k == nlines - 1 else 0)], [yy, yy], color=TXT_E,
                lw=1.6, solid_capstyle="round", zorder=4)


def _cloud(n, a, b, keep=0.8, seed=3):
    """Points strictly inside an ellipse of semi-axes (a, b), scaled by `keep`."""
    g = np.random.default_rng(seed)
    pts = []
    while len(pts) < n:
        p = g.normal(size=2) * np.array([a * 0.45, b * 0.45])
        if (p[0] / a) ** 2 + (p[1] / b) ** 2 < keep ** 2:
            pts.append(p)
    return np.array(pts)


def inset(x, y, w, h, mode):
    clip = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.5", fc="white",
                          ec="#C9CFD6", lw=0.9, zorder=2)
    ax.add_patch(clip); BOXES.append((x, y, w, h))
    cx, cy = x + w * 0.40, y + h * 0.42          # trained region, left of centre
    ea, eb = w * 0.27, h * 0.25                  # ellipse semi-axes
    ax.add_patch(Ellipse((cx, cy), 2 * ea, 2 * eb, fc="#EEF3FA", ec=BLUE_E, lw=1.1,
                         ls=(0, (3, 2)), zorder=3))
    inside = _cloud(26, ea, eb, keep=0.78, seed=3) + np.array([cx, cy])
    # shifted cloud: rotated, mostly outside the region, fully inside the inset
    th = np.deg2rad(35)
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    sc = np.array([x + w * 0.78, y + h * 0.40])
    shifted = (_cloud(26, ea * 0.55, eb * 0.95, keep=0.8, seed=5) @ R.T) + sc
    if mode == "match":
        ax.scatter(inside[:, 0], inside[:, 1], s=10, c=TEAL_E, zorder=5, lw=0)
    elif mode == "shift":
        ax.scatter(shifted[:, 0], shifted[:, 1], s=10, c=RED, zorder=5, lw=0)
    else:
        ax.scatter(shifted[:, 0], shifted[:, 1], s=9, c=GRAY_E, zorder=4, lw=0, alpha=0.55)
        ax.scatter(inside[:, 0], inside[:, 1], s=10, c=ORG_E, zorder=5, lw=0)
        a = FancyArrowPatch((sc[0] - 0.2, sc[1] + 0.9), (cx + ea * 0.35, cy + eb * 0.55),
                            arrowstyle="-|>", mutation_scale=12, color=INK, lw=2.0, zorder=7,
                            shrinkA=0, shrinkB=0, connectionstyle="arc3,rad=0.35")
        a.set_path_effects([pe.Stroke(linewidth=4.2, foreground="white"), pe.Normal()])
        ax.add_patch(a)
    T(x + 0.5, y + h - 0.95, "input space", fs=F_TINY, color=MUTED, ha="left")


# =============================================================
# Legend (single line across the top)
# =============================================================
lx = 1.0
for fc, ec, lab in [(TXT_F, TXT_E, "text block"), (ORG_F, ORG_E, "trainable maps (RelaySpec)"),
                    (BLUE_F, BLUE_E, "drafter (frozen)"), (TEAL_F, TEAL_E, "target model (frozen)"),
                    (PURP_F, PURP_E, "merged projection")]:
    box(lx, 87.5, 1.6, 1.6, fc, ec, lw=1.1, r=0.3)
    t = T(lx + 2.2, 88.3, lab, fs=F_SMALL, ha="left")
    fig.canvas.draw()
    bb = t.get_window_extent(fig.canvas.get_renderer())
    lx = ax.transData.inverted().transform([[bb.x1, bb.y1]])[0][0] + 2.4

# =============================================================
# (a) Motivation
# =============================================================
AX0, AW = 0.5, 42.0
panel(AX0, 30.0, AW, 56.5, "a", "Why a drafter is tied to its target")
rows = [(69.6, "match", "Original\ntarget"), (53.2, "shift", "New\ntarget"), (36.8, "relay", "New\ntarget")]
titles = ["Original target and drafter", "Target changes (LoRA, different size/family)", "RelaySpec maps the new features"]
cols = [GREEN, RED, ORG_E]
for k, (y0, mode, lab) in enumerate(rows):
    h0 = 9.3
    yc = y0 + h0 / 2
    step_title(1.6, y0 + h0 + 1.4, k + 1, titles[k], cols[k], fs=11.0)
    text_chip(1.8, y0 + 0.6, 4.6, h0 - 1.2, nlines=2, fs=F_TINY)
    arrow((6.4, yc), (7.6, yc), lw=1.2, ms=8)
    box(7.6, y0, 7.8, h0, TEAL_F, TEAL_E, lab, fs=F_SMALL, weight="bold", lw=1.5)
    T(14.7, y0 + h0 - 0.7, "❄", fs=8, color=TEAL_E)
    col = RED if mode == "shift" else INK
    if mode == "relay":
        arrow((15.4, yc), (16.3, yc), lw=1.2, ms=8)
        box(16.3, yc - 1.4, 2.3, 2.8, ORG_F, ORG_E, r"$W$", fs=12, lw=1.5, r=0.35)
        arrow((18.6, yc), (19.5, yc), lw=1.2, ms=8)
    else:
        arrow((15.4, yc), (19.5, yc), lw=1.2, ms=8, color=col)
        T(17.45, yc + 1.25, r"$h^{(o)}$" if mode == "match" else r"$h$", fs=F_MATH, color=col)
    inset(19.5, y0, 11.0, h0, mode)
    arrow((30.5, yc), (31.7, yc), lw=1.2, ms=8, color=col)
    box(31.7, y0, 7.0, h0, BLUE_F, BLUE_E, "Drafter", fs=F_SMALL, weight="bold", lw=1.5)
    T(38.0, y0 + h0 - 0.7, "❄", fs=8, color=BLUE_E)
    mark(40.7, yc, mode != "shift")
    cap_in = {"match": "in-distribution\nfeatures", "shift": "feature shift or\ndimension width mismatch",
              "relay": "mapped to inputs\nthe drafter can use"}[mode]
    cap_dr = {"match": "high\nacceptance", "shift": "low\nacceptance", "relay": "unchanged"}[mode]
    T(23.0 if mode == "shift" else 25.0, y0 - 2.0, cap_in, fs=F_TINY, color=RED if mode == "shift" else MUTED)  # wider two-line caption: shift left to clear "low acceptance"
    T(35.2, y0 - 2.0, cap_dr, fs=F_TINY, color=RED if mode == "shift" else GREEN)

# =============================================================
# (b) Method
# =============================================================
BX0 = 43.5
panel(BX0, 30.0, 66.0, 56.5, "b", "Method: train one linear map per feature stream")

# text block input
tbx, tby, tbw, tbh = 45.0, 61.0, 5.2, 14.0
text_chip(tbx, tby, tbw, tbh, nlines=5, fs=F_SMALL)
T(tbx + tbw / 2, tby + tbh + 1.3, "input", fs=F_SMALL, weight="bold", color=TXT_INK)
arrow((tbx + tbw, 68.0), (51.6, 68.0), lw=1.3, ms=9, color=TXT_INK)

# new target with five feature streams
tx0, ty0, tw, th = 51.6, 57.5, 9.0, 22.5
box(tx0, ty0, tw, th, TEAL_F, TEAL_E, lw=1.6)
T(tx0 + tw / 2, ty0 + th - 1.5, "New target", fs=F_SMALL, weight="bold")
ys = [74.8, 71.0, 67.2, 63.4, 59.6]
SX, SY = 77.2, 67.2
for i, (yc, L) in enumerate(zip(ys, ["1", "9", "17", "25", "33"])):
    ax.add_patch(FancyBboxPatch((tx0 + 0.9, yc - 1.1), tw - 1.8, 2.2, boxstyle="round,pad=0,rounding_size=0.25",
                                fc="white", ec=TEAL_E, lw=0.9, zorder=3))
    T(tx0 + tw / 2, yc, f"layer {L}", fs=F_TINY, color=TEAL_E)
    ax.add_patch(Circle((tx0 + tw, yc), 0.35, fc=TEAL_E, ec="white", lw=0.7, zorder=6))
    arrow((tx0 + tw + 0.4, yc), (64.0, yc), lw=1.1, ms=8)
    T(61.9, yc + 1.15, rf"$h_{i+1}$", fs=12)
    box(64.0, yc - 1.3, 4.2, 2.6, ORG_F, ORG_E, rf"$W_{i+1}$", fs=12.5, lw=1.5, r=0.4)
    arrow((68.2, yc), (70.0, yc), lw=1.1, ms=8)
    box(70.0, yc - 1.3, 4.2, 2.6, BLUE_F, BLUE_E, rf"$F_{i+1}$", fs=12.5, lw=1.2, r=0.4)
    d = np.array([SX - 74.2, SY - yc]); d /= np.linalg.norm(d)
    arrow((74.2, yc), (SX - 1.3 * d[0], SY - 1.3 * d[1]), lw=1.0, ms=7)
box(63.3, 58.0, 5.6, 18.5, "none", ORG_E, lw=1.6, ls=DASH, r=0.6, z=1)
T(66.1, 78.7, "RelaySpec\n(ours)", fs=F_SMALL, color=ORG_E, weight="bold")
T(72.1, 57.2, "fusion", fs=F_SMALL, color=BLUE_E, weight="bold")

ax.add_patch(Circle((SX, SY), 1.3, fc="white", ec=INK, lw=1.3, zorder=5))
T(SX, SY + 0.05, r"$\Sigma$", fs=12.5)
arrow((SX + 1.3, SY), (79.6, SY), lw=1.1, ms=8)
box(79.6, SY - 2.4, 4.9, 4.8, BLUE_F, BLUE_E, "RMS\nNorm", fs=F_TINY, lw=1.2, r=0.4)
arrow((84.5, SY), (86.2, SY), lw=1.4, ms=9, color=ORG_E)

cb_x, cb_y0, cb_y1 = 86.2, 58.5, 76.5
ax.add_patch(FancyBboxPatch((cb_x, cb_y0), 1.4, cb_y1 - cb_y0, boxstyle="round,pad=0,rounding_size=0.4",
                            fc=ORG_F, ec=ORG_E, lw=1.5, zorder=5))
BOXES.append((cb_x, cb_y0, 1.4, cb_y1 - cb_y0))
T(cb_x + 0.7, cb_y1 + 1.4, r"$\hat c_t$", fs=F_MATH, color=ORG_E)
T(cb_x - 0.3, cb_y0 + 1.0, "context", fs=F_TINY, color=MUTED, ha="right")

dx, dy, dw, dh = 90.2, 57.5, 18.3, 19.5
box(dx, dy, dw, dh, BLUE_F, BLUE_E, lw=1.7)
T(dx + dw / 2, dy + dh - 1.6, "Frozen DFlash drafter", fs=F_SMALL, weight="bold")
T(dx + dw - 0.75, dy + dh - 0.75, "❄", fs=8, color=BLUE_E)
for ly in [59.7, 62.7, 65.7, 68.7, 71.7]:
    ax.add_patch(FancyBboxPatch((dx + 1.5, ly - 1.1), dw - 3.0, 2.2, boxstyle="round,pad=0,rounding_size=0.25",
                                fc="white", ec=BLUE_E, lw=0.9, zorder=3))
    T(dx + dw / 2, ly, "attention + MLP", fs=F_TINY, color=BLUE_E)
    arrow((cb_x + 1.4, ly), (dx + 1.5, ly), lw=0.9, ms=6, color=ORG_E)
T(88.9, 74.0, "K,V", fs=F_TINY, color=ORG_E)

ts, tg = 1.7, 0.3
sx_in = dx + (dw - (8 * (ts + tg) - tg)) / 2
tokens(sx_in, 54.4, ["a"] + ["m"] * 7, s=ts, gap=tg, labels=["A"] + ["M"] * 7, fs=9)
arrow((dx + dw / 2, 56.1), (dx + dw / 2, dy), lw=1.0, ms=7)
T(sx_in + 8 * (ts + tg) + 0.35, 55.25, "\u2026", fs=11, color=MUTED)
T(dx + dw / 2, 52.8, "A = anchor, M = mask token", fs=F_TINY, color=MUTED)
tokens(sx_in, 78.2, ["d"] * 8, s=ts, gap=tg, labels=[str(k + 1) for k in range(8)], fs=9)
arrow((dx + dw / 2, dy + dh), (dx + dw / 2, 78.2), lw=1.0, ms=7)
T(sx_in + 8 * (ts + tg) + 0.35, 79.05, "\u2026", fs=11, color=MUTED)
T(108.5, 81.5, "draft tokens → verified by the target", fs=F_TINY, color=ORG_E,
  weight="bold", ha="right")

T(53.5, 53.8, r"$\hat c_t = N\,(\,\sum_{i=1}^{5} F_i W_i h_{i,t}\,)$", fs=F_MATH)

# ---- Case cards ----
cy0, ch = 30.3, 20.5
hb = 2.6


def card(x, w, title):
    box(x, cy0, w, ch, "white", ORG_E, lw=1.3)
    box(x, cy0 + ch - hb, w, hb, ORG_F, ORG_E, lw=0, r=0.5, check=False)
    T(x + w / 2, cy0 + ch - hb / 2, title, fs=F_SMALL, weight="bold", color="#9A4E0C")


c1x, c1w = 45.0, 31.4
card(c1x, c1w, "Case 1 · LoRA-fine-tuned target")
hx, hy, hs = 46.3, 41.4, 5.2
for r_ in range(7):
    for c_ in range(7):
        ax.add_patch(Rectangle((hx + c_ * hs / 7, hy + r_ * hs / 7), hs / 7, hs / 7,
                               fc=ORG_E if r_ == 6 - c_ else "#FFF6EC", ec="white", lw=0.4, zorder=4))
T(hx + hs / 2, 40.2, r"init $W_i = I$", fs=F_SMALL)
T(53.2, 47.3, "Starts from the unadapted drafter\nand is trained on responses\ngenerated by the LoRA target.",
  fs=F_TINY, ha="left", va="top")
T(46.3, 37.4, "target", fs=F_TINY, color=MUTED, ha="left")
T(46.3, 34.9, "draft", fs=F_TINY, color=MUTED, ha="left")
tokens(51.6, 36.45, ["t"] * 6, s=1.9, gap=0.3, labels=[rf"$y_{k+1}$" for k in range(6)], fs=9)
tokens(51.6, 33.95, ["ok"] * 4 + ["x", "n"], s=1.9, gap=0.3, labels=["✓"] * 4 + ["✗", ""])
ax.plot([51.6, 51.6 + 5 * 2.2 - 0.3], [33.45, 33.45], color=ORG_E, lw=2.0, zorder=5, solid_capstyle="round")
T(65.6, 36.2, "stops at the\nfirst rejection", fs=F_TINY, color=MUTED, ha="left")
T(c1x + c1w / 2, 31.75, r"$\mathcal{L}_{\mathrm{AUF}} = -\Sigma_{b,j}\, m_{bj}\, s_{bj} \log q_{bj}(y_{bj})$", fs=12)

c2x, c2w = 77.6, 30.9
card(c2x, c2w, "Case 2 · Cross-model transfer")
box(78.6, 37.0, 3.2, 8.4, TXT_F, TXT_E, "text", fs=F_TINY, weight="bold", color=TXT_INK, lw=1.2, r=0.35)
arrow((81.8, 42.6), (83.0, 43.6), lw=1.0, ms=6)
arrow((81.8, 39.8), (83.0, 38.8), lw=1.0, ms=6)
box(83.0, 42.1, 7.4, 3.0, TEAL_F, TEAL_E, "new target", fs=F_TINY, lw=1.2, r=0.4)
box(83.0, 37.0, 7.4, 3.6, GRAY_F, GRAY_E, "original\ntarget", fs=9, lw=1.2, r=0.4, ls=(0, (3, 2)))


def vec(x, y, n, fc, ec, cw=1.05):
    for k in range(n):
        ax.add_patch(Rectangle((x + k * cw, y), cw, cw, fc=fc, ec=ec, lw=0.7, zorder=5))
    BOXES.append((x, y, n * cw, cw))


arrow((90.4, 43.6), (91.6, 43.6), lw=1.0, ms=6)
vec(91.6, 43.07, 6, TEAL_F, TEAL_E)
T(94.75, 45.4, r"$h_i$", fs=12)
arrow((97.9, 43.6), (98.8, 43.6), lw=0.9, ms=5)
box(98.8, 42.3, 2.6, 2.6, ORG_F, ORG_E, r"$W_i$", fs=11, lw=1.3, r=0.35)
arrow((101.4, 43.6), (102.4, 43.6), lw=0.9, ms=5)
vec(102.4, 43.07, 4, ORG_F, ORG_E)
T(104.5, 45.4, r"$W_i h_i$", fs=12)
T(104.5, 41.6, r"$\approx$", fs=13, color=ORG_E)
vec(102.4, 38.27, 4, GRAY_F, "#7D8793")
dashed_arrow((90.4, 38.8), (102.4, 38.8), color="#7D8793", lw=1.0, head=0.9, ms=7)
T(100.3, 40.3, r"$h_i^{(o)}$", fs=12)
T(93.0, 34.5, "Both targets read the same new-target text.\nThe original target is needed only for training.",
  fs=F_TINY, color=MUTED)
T(c2x + c2w / 2, 31.7, r"$\mathcal{L}_{\mathrm{MSE}} = \mathrm{mean}_i\, D(W_i h_i, h_i^{(o)}) + D(\hat c, c^{(o)})$", fs=12)

# training-signal arrows
dashed_arrow((66.1, cy0 + ch), (66.1, 58.0))
T(67.0, 53.9, "gradients update\nonly $W_i$", fs=F_TINY, color=ORG_E, ha="left")
dashed_arrow((cb_x + 0.7, cy0 + ch), (cb_x + 0.7, cb_y0))
T(cb_x - 0.3, 54.4, "loss also\nmatches $\\hat c$", fs=F_TINY, color=ORG_E, ha="right")

# =============================================================
# (c) Inference
# =============================================================
panel(0.5, 0.5, 109.0, 28.5, "c", "Inference: merge once, then draft, verify and serve")
for xs in (30.6, 72.6):
    ax.plot([xs, xs], [2.0, 23.8], color="#D5DAE1", lw=1.0, zorder=1)
ST_Y = 22.4

# 1. merge
step_title(1.8, ST_Y, 1, "Merge maps into the fusion", PURP_E)
my = 16.0
box(2.2, my, 4.0, 3.4, BLUE_F, BLUE_E, r"$F_i$", fs=12.5, lw=1.3, r=0.3)
T(4.2, 14.7, r"$d_d{\times}d_r$", fs=10, color=MUTED)
T(7.25, my + 1.7, r"$\times$", fs=13)
box(9.0, my, 5.4, 3.4, ORG_F, ORG_E, r"$W_i$", fs=12.5, lw=1.3, r=0.3)
T(11.7, 14.7, r"$d_r{\times}d_t$", fs=10, color=MUTED)
box(8.3, 13.6, 6.8, 6.4, "none", ORG_E, lw=1.4, ls=DASH, r=0.4, z=1)
T(11.7, 20.9, "RelaySpec (ours)", fs=F_TINY, color=ORG_E, weight="bold")
T(16.2, my + 1.7, r"$=$", fs=13)
box(17.6, my, 6.0, 3.4, PURP_F, PURP_E, r"$F_iW_i$", fs=12.5, lw=1.3, r=0.3)
T(20.6, 14.7, r"$d_d{\times}d_t$", fs=10, color=MUTED)
arrow((20.6, 13.9), (20.6, 11.9), lw=1.0, ms=6, color=PURP_E)
for k in range(5):
    box(2.2 + k * 4.75, 8.3, 4.55, 3.6, PURP_F, PURP_E, rf"$F_{k+1}W_{k+1}$", fs=10.5, lw=1.1, r=0.2)
T(26.0, 10.1, r"$=G$", fs=13, color=PURP_E, ha="left")
T(15.5, 4.5, "done once before inference, so the\ndrafter still runs a single projection", fs=F_TINY, color=MUTED)

# 2. draft and verify
step_title(31.8, ST_Y, 2, "Draft, then verify in parallel", TEAL_E)
s2, g2 = 1.9, 0.25
st2 = s2 + g2
tx = 45.0
rows2 = {"input": 18.6, "draft": 15.8, "verify": 13.0, "next": 9.6}
for lab, yy in rows2.items():
    T(32.0, yy + s2 / 2, lab, fs=F_TINY, color=MUTED, ha="left")
box(36.8, 18.6, tx - 0.3 - 36.8, s2, TXT_F, TXT_E, "text block", fs=F_TINY, lw=1.0, r=0.25,
    color=TXT_INK, check=False)
tokens(tx, 18.6, ["a"], s=s2, gap=g2, labels=["A"])
T(tx + st2 + 0.3, 18.6 + s2 / 2, "← last accepted token = anchor A", fs=F_TINY, color=BLUE_E, ha="left")
tokens(tx, 15.8, ["a"] + ["d"] * 11, s=s2, gap=g2, labels=["A"] + [""] * 11)
tokens(tx, 13.0, ["n"] + ["ok"] * 7 + ["x"] + ["n"] * 3, s=s2, gap=g2,
       labels=[""] + ["✓"] * 7 + ["✗", "", "", ""])
tokens(tx + st2, 9.6, ["ok"] * 7 + ["fix"] + ["d"] * 3, s=s2, gap=g2, labels=[""] * 7 + ["A", "", "", ""])
T(71.6, 8.1, "the target's correction becomes the next anchor", fs=F_TINY, color=BLUE_E, ha="right")
T(51.6, 4.3, "accepted tokens and the correction are\nappended to the text block", fs=F_TINY, color=MUTED)

# 3. multi-LoRA serving
step_title(73.8, ST_Y, 3, "Many LoRA targets share one drafter", BLUE_E)
for nm, yb in zip(["LoRA 1", "LoRA 2", "LoRA 3"], [17.4, 12.6, 7.8]):
    box(74.2, yb - 1.7, 8.6, 3.4, TEAL_F, TEAL_E, nm, fs=F_TINY, lw=1.0, r=0.35)
    arrow((82.8, yb), (84.4, yb), lw=1.0, ms=6)
    box(84.4, yb - 1.5, 3.8, 3.0, PURP_F, PURP_E, r"$G$", fs=12, lw=1.2, r=0.35)
    arrow((88.2, yb), (91.6, 12.6), lw=1.0, ms=6)
box(83.7, 5.5, 5.2, 14.4, "none", ORG_E, lw=1.4, ls=DASH, r=0.4, z=1)
T(85.2, 3.4, "one merged projection\nper target (RelaySpec)", fs=F_TINY, color=ORG_E)
net(91.6, 5.2, 17.0, 15.2, BLUE_F, BLUE_E, "Shared frozen drafter", nl=5, lab_fs=F_SMALL,
    bar_label="attention + MLP", bar_fs=9, snow=False)
T(100.1, 3.4, "one copy serves\nall targets", fs=F_TINY, color=MUTED)


# =============================================================
# Overlap checker
# =============================================================
def check():
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    inv = ax.transData.inverted()
    bbs = []
    for t in ax.texts:
        if not t.get_text().strip():
            continue
        bb = t.get_window_extent(rend)
        (x0, y0), (x1, y1) = inv.transform([[bb.x0, bb.y0], [bb.x1, bb.y1]])
        bbs.append((x0, y0, x1, y1, t.get_text().replace("\n", " ")[:38]))
    probs, pad = [], 0.12
    for i in range(len(bbs)):
        a = bbs[i]
        for b in bbs[i + 1:]:
            if a[0] < b[2] - pad and b[0] < a[2] - pad and a[1] < b[3] - pad and b[1] < a[3] - pad:
                probs.append(f"TEXT/TEXT  '{a[4]}' x '{b[4]}'")
    for a in bbs:
        for (x, y, w, h) in BOXES:
            inside = a[0] >= x - pad and a[2] <= x + w + pad and a[1] >= y - pad and a[3] <= y + h + pad
            apart = a[2] <= x + pad or a[0] >= x + w - pad or a[3] <= y + pad or a[1] >= y + h - pad
            if not inside and not apart:
                probs.append(f"TEXT/BOX   '{a[4]}' crosses box ({x:.1f},{y:.1f},{w:.1f},{h:.1f})")
        for (cx, cy, r) in CIRCLES:
            nx = min(max(cx, a[0]), a[2]); ny = min(max(cy, a[1]), a[3])
            if (nx - cx) ** 2 + (ny - cy) ** 2 < r ** 2 and not (a[0] > cx - r and a[2] < cx + r):
                probs.append(f"TEXT/CIRC  '{a[4]}'")
        if a[0] < 0.2 or a[2] > W - 0.2 or a[1] < 0.2 or a[3] > H - 0.2:
            probs.append(f"OUTSIDE    '{a[4]}'")
    for arr in ARROWS:
        paths, _ = arr._get_path_in_displaycoord()
        pts = inv.transform(np.vstack([p.interpolated(30).vertices for p in paths]))
        for a in bbs:
            m = (pts[:, 0] > a[0] + 0.1) & (pts[:, 0] < a[2] - 0.1) & (pts[:, 1] > a[1] + 0.1) & (pts[:, 1] < a[3] - 0.1)
            if m.any():
                probs.append(f"ARROW/TEXT '{a[4]}'")
    for (cx, cy, r) in CIRCLES:
        for (x, y, w, h) in BOXES:
            if w > 40:
                continue
            nx = min(max(cx, x), x + w); ny = min(max(cy, y), y + h)
            if (nx - cx) ** 2 + (ny - cy) ** 2 < r ** 2:
                probs.append(f"CIRC/BOX   ({cx:.1f},{cy:.1f}) x ({x:.1f},{y:.1f},{w:.1f},{h:.1f})")
    for i in range(len(BOXES)):
        x, y, w, h = BOXES[i]
        for X, Y, Ww, Hh in BOXES[i + 1:]:
            inter = x < X + Ww and X < x + w and y < Y + Hh and Y < y + h
            a_in_b = x >= X and y >= Y and x + w <= X + Ww and y + h <= Y + Hh
            b_in_a = X >= x and Y >= y and X + Ww <= x + w and Y + Hh <= y + h
            if inter and not a_in_b and not b_in_a:
                probs.append(f"BOX/BOX    ({x:.1f},{y:.1f},{w:.1f},{h:.1f}) x ({X:.1f},{Y:.1f},{Ww:.1f},{Hh:.1f})")
    print("\n".join(probs) if probs else "no overlaps found")


if "--check" in sys.argv:
    check()
out = next((a for a in sys.argv[1:] if not a.startswith("--")), ".")
fig.savefig(f"{out}/relayspec_overview_v3.pdf", bbox_inches="tight", pad_inches=0.03)
fig.savefig(f"{out}/relayspec_overview_v3.png", dpi=300, bbox_inches="tight", pad_inches=0.03)
print("saved")