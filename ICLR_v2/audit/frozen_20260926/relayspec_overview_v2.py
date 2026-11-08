"""Figure 1 (RelaySpec overview). Copied from the authors' fig_1.py (2026-09-26) with four label fixes:
"no added inference cost" -> "no separate map at inference"; "through the drafter" -> "through the drafter
transformer"; "low acceptance" -> "low acceptance or incompatible"; "PCB" -> "KiCad".
Usage: python3 relayspec_overview_v2.py <out_dir> [--check]"""
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle, Rectangle, Ellipse

plt.rcParams.update({"font.family": ["FreeSans", "DejaVu Sans"], "mathtext.fontset": "cm",
                     "pdf.fonttype": 42})

INK = "#1F2A37"; MUTED = "#5B6675"
BLUE_F, BLUE_E = "#E4EDF8", "#3A6AA8"
ORG_F, ORG_E = "#FFE7CF", "#E0761A"
TEAL_F, TEAL_E = "#E2F3EF", "#2A8C79"
RED = "#C0392B"; GREEN = "#2E9D5B"
GRAY_F, GRAY_E = "#F1F2F4", "#9AA3AE"
PURP_F, PURP_E = "#EFE6F8", "#7B4FB0"
TXT_F, TXT_E = "#F4F1EA", "#8A7F6B"          # text-block colour (warm gray)
PANEL = "#FAFBFC"
DASH = (0, (4, 2.5))

W, H = 210, 104
fig = plt.figure(figsize=(21, 10.4))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
rng = np.random.default_rng(7)

# registries used by the overlap checker
BOXES, ARROWS, CIRCLES = [], [], []


def box(x, y, w, h, fc, ec, txt="", fs=10, lw=1.4, r=0.8, color=INK, weight="normal",
        ls="-", z=2, tx=None, ty=None, ha="center", check=True):
    p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                       fc=fc, ec=ec, lw=lw, ls=ls, zorder=z)
    ax.add_patch(p)
    if check:
        BOXES.append((x, y, w, h))
    if txt:
        ax.text(tx if tx is not None else x + w / 2, ty if ty is not None else y + h / 2, txt,
                ha=ha, va="center", fontsize=fs, color=color, weight=weight, zorder=z + 1,
                linespacing=1.25)


def arrow(p, q, color=INK, lw=1.4, ls="-", ms=11, cs="arc3", z=4, style="-|>"):
    a = FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=ms, color=color, lw=lw,
                        ls=ls, connectionstyle=cs, zorder=z, shrinkA=0, shrinkB=0)
    ax.add_patch(a)
    ARROWS.append(a)


def T(x, y, s, fs=10, color=INK, ha="center", va="center", weight="normal", z=8, style="normal", rot=0):
    return ax.text(x, y, s, fontsize=fs, color=color, ha=ha, va=va, weight=weight, zorder=z,
                   linespacing=1.3, style=style, rotation=rot)


def numdot(x, y, n, col):
    """Numbered step marker: digit centred inside its circle."""
    ax.add_patch(Circle((x, y), 1.15, fc=col, ec="none", zorder=6))
    T(x, y - 0.05, str(n), fs=8.2, color="white", weight="bold", va="center_baseline", z=7)


def step_title(x, y, n, s, col, fs=9.8):
    numdot(x + 1.15, y, n, col)
    T(x + 3.1, y, s, fs=fs, ha="left", weight="bold", color=col)


def mark(x, y, ok):
    col = GREEN if ok else RED
    ax.add_patch(Circle((x, y), 1.35, fc="white", ec=col, lw=1.4, zorder=9))
    CIRCLES.append((x, y, 1.35))
    T(x, y - 0.05, "✓" if ok else "✗", fs=9.5, color=col, weight="bold",
      va="center_baseline", z=10)


CMAP = {"a": ("#DCE6F5", BLUE_E), "m": ("#FFFFFF", "#9AA3AE"), "ok": ("#DFF3E6", GREEN),
        "x": ("#F9E0DD", RED), "fix": ("#E3ECF8", BLUE_E), "n": ("#F6F6F6", "#CDD2D8"),
        "d": ("#FFF1E2", ORG_E), "t": ("#FFFFFF", TEAL_E), "p": (TXT_F, TXT_E)}


def tokens(x, y, states, s=2.0, gap=0.3, labels=None, fs=7.2):
    for k, st in enumerate(states):
        fc, ec = CMAP[st]
        xx = x + k * (s + gap)
        ax.add_patch(FancyBboxPatch((xx, y), s, s, boxstyle="round,pad=0,rounding_size=0.3",
                                    fc=fc, ec=ec, lw=1.0, zorder=5))
        if labels and labels[k]:
            T(xx + s / 2, y + s / 2, labels[k], fs=fs, color=ec, weight="bold", z=7)
    return x + len(states) * (s + gap) - gap


def panel(x, y, w, h, letter, title):
    box(x, y, w, h, PANEL, "#D5DAE1", lw=1.0, r=1.5, z=0)
    ax.add_patch(Circle((x + 3.2, y + h - 3.2), 1.7, fc=INK, ec="none", zorder=3))
    T(x + 3.2, y + h - 3.25, letter, fs=11, color="white", weight="bold", va="center_baseline")
    T(x + 6.0, y + h - 3.2, title, fs=12.5, ha="left", weight="bold")


def net(x, y, w, h, fc, ec, label, nl=5, snow=True, lab_fs=8.5, ls="-", bar_label=None):
    """Stylised network: rounded box with stacked layer bars."""
    box(x, y, w, h, fc, ec, lw=1.5, ls=ls)
    top = y + h - 3.6
    T(x + w / 2, y + h - 1.9, label, fs=lab_fs, weight="bold")
    bot = y + 1.0
    step = (top - bot) / nl
    for k in range(nl):
        yy = bot + k * step + 0.2 * step
        ax.add_patch(FancyBboxPatch((x + 1.0, yy), w - 2.0, step * 0.6,
                                    boxstyle="round,pad=0,rounding_size=0.25",
                                    fc="white", ec=ec, lw=0.8, zorder=3, alpha=0.95))
        if bar_label:
            T(x + w / 2, yy + step * 0.3, bar_label, fs=7.2, color=ec)
    if snow:
        T(x + w - 1.1, y + h - 1.1, "❄", fs=7.5, color=ec)


def textblock_chip(x, y, w, h):
    """Small 'text block' icon: prompt lines + generated lines."""
    box(x, y, w, h, TXT_F, TXT_E, lw=1.3, r=0.5)
    T(x + w / 2, y + h - 1.5, "text", fs=7.4, weight="bold", color="#5E5443")
    T(x + w / 2, y + h - 2.9, "block", fs=7.4, weight="bold", color="#5E5443")
    ys = np.linspace(y + 1.1, y + h - 4.4, 4)
    for k, yy in enumerate(ys[::-1]):
        col = TXT_E if k < 2 else GREEN
        ax.plot([x + 0.9, x + w - 0.9 - (0.9 if k == 3 else 0)], [yy, yy], color=col, lw=1.6,
                solid_capstyle="round", zorder=4)


BASE = rng.normal(size=(38, 2)) * np.array([1.0, 0.45])


def inset(x, y, w, h, mode):
    clip = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.6", fc="white",
                          ec="#C9CFD6", lw=0.9, zorder=2)
    ax.add_patch(clip)
    BOXES.append((x, y, w, h))
    cx, cy = x + w / 2, y + h / 2 - 0.9
    sx, sy = w * 0.17, h * 0.2
    ax.add_patch(Ellipse((cx, cy), w * 0.6, h * 0.5, fc="#EEF3FA", ec=BLUE_E,
                         lw=1.1, ls=(0, (3, 2)), zorder=3))
    P = BASE * np.array([sx, sy])
    th = np.deg2rad(58)
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    Q = (BASE @ R.T) * np.array([sx * 0.7, sy * 1.05]) + np.array([w * 0.2, 0.0])
    if mode == "match":
        ax.scatter(cx + P[:, 0], cy + P[:, 1], s=7, c=TEAL_E, zorder=5, lw=0).set_clip_path(clip)
    elif mode == "shift":
        ax.scatter(cx + Q[:, 0], cy + Q[:, 1], s=7, c=RED, zorder=5, lw=0, alpha=0.85).set_clip_path(clip)
    else:
        ax.scatter(cx + Q[:, 0], cy + Q[:, 1], s=6, c=GRAY_E, zorder=4, lw=0, alpha=0.6).set_clip_path(clip)
        ax.scatter(cx + P[:, 0], cy + P[:, 1], s=7, c=ORG_E, zorder=5, lw=0).set_clip_path(clip)
        for k in [5, 19, 27]:
            a = FancyArrowPatch((cx + Q[k, 0], cy + Q[k, 1]), (cx + P[k, 0], cy + P[k, 1]),
                                arrowstyle="-|>", mutation_scale=5, color=ORG_E, lw=0.7, zorder=4,
                                shrinkA=0, shrinkB=0)
            ax.add_patch(a); a.set_clip_path(clip)
    T(x + 0.6, y + h - 1.0, "drafter's input space", fs=6.4, color=MUTED, ha="left")


# =============================================================
# Title + legend
# =============================================================
T(2, 101.3, "RelaySpec: reuse a frozen speculative drafter for a new target by learning only linear input maps",
  fs=14.5, weight="bold", ha="left")
lx = W - 2
for fc, ec, lab, tw in [(PURP_F, PURP_E, "merged projection", 13.6),
                        (TEAL_F, TEAL_E, "target model (frozen)", 15.6),
                        (BLUE_F, BLUE_E, "drafter (frozen)", 12.4),
                        (ORG_F, ORG_E, "trainable maps (RelaySpec)", 19.0),
                        (TXT_F, TXT_E, "text block", 8.8)]:
    lx -= tw
    box(lx, 100.2, 2.2, 2.2, fc, ec, lw=1.2, r=0.4)
    T(lx + 3.0, 101.3, lab, fs=9, ha="left")
    lx -= 2.2

# =============================================================
# (a) Why
# =============================================================
panel(1.5, 2, 49.5, 95.5, "a", "Motivation: a drafter is tied to its target")

rows = [(74.5, "match", "Original\ntarget"), (51.5, "shift", "New\ntarget"), (28.5, "relay", "New\ntarget")]
row_titles = ["Original pairing", "The target changes (LoRA, larger model, new family)",
              "RelaySpec: align the new features"]
row_cols = [GREEN, RED, ORG_E]
for k, (y0, mode, lab) in enumerate(rows):
    step_title(3.5, y0 + 14.2, k + 1, row_titles[k], row_cols[k])
    yc = y0 + 5.75
    textblock_chip(3.5, y0 + 1.5, 5.2, 8.5)
    arrow((8.7, yc), (10.2, yc), lw=1.2, ms=8)
    net(10.2, y0, 8.3, 11.5, TEAL_F, TEAL_E, lab, nl=4, lab_fs=7.8)
    if mode == "relay":
        arrow((18.5, yc), (20.1, yc), lw=1.2, ms=8)
        box(20.1, yc - 1.8, 3.4, 3.6, ORG_F, ORG_E, r"$W$", fs=11, lw=1.6, r=0.5)
        arrow((23.5, yc), (25.2, yc), lw=1.2, ms=8)
    else:
        col = RED if mode == "shift" else INK
        arrow((18.5, yc), (25.2, yc), lw=1.2, ms=8, color=col)
        T(21.85, yc + 1.4, r"$h^{(o)}$" if mode == "match" else r"$h$", fs=10, color=col)
    inset(25.2, y0, 11.6, 11.5, mode)
    col = RED if mode == "shift" else INK
    arrow((36.8, yc), (38.6, yc), lw=1.2, ms=8, color=col)
    net(38.6, y0, 7.6, 11.5, BLUE_F, BLUE_E, "Drafter", nl=4, lab_fs=7.8)
    mark(48.1, yc, mode != "shift")
    cap_in = {"match": "in-distribution\nfeatures", "shift": "feature shift or\nwidth mismatch",
              "relay": "aligned to the\ntrained distribution"}[mode]
    cap_dr = {"match": "high\nacceptance", "shift": "low acceptance\nor incompatible", "relay": "reused\nas is"}[mode]
    ccol = {"match": GREEN, "shift": RED, "relay": GREEN}[mode]
    T(31.0, y0 - 1.9, cap_in, fs=7.3, color=RED if mode == "shift" else MUTED)
    T(42.4, y0 - 1.9, cap_dr, fs=7.3, color=ccol)

# comparison cards
box(3.5, 4.0, 21.5, 16.0, GRAY_F, GRAY_E, lw=1.1)
T(14.25, 17.6, "Alternative: retraining", fs=9.6, weight="bold", color=MUTED)
T(14.25, 11.9, "a new drafter per target,\ntrained on a large generated\ncorpus with full backpropagation", fs=7.9, color=MUTED)
T(14.25, 6.4, "✗ expensive for every target", fs=8.4, color=RED, weight="bold")
box(27.0, 4.0, 21.5, 16.0, ORG_F, ORG_E, lw=1.7)
T(37.75, 17.6, "RelaySpec", fs=10, weight="bold", color=ORG_E)
T(37.75, 11.9, "train only K linear maps on\na few thousand responses\ngenerated by the new target", fs=7.9)
T(37.75, 6.4, "✓ drafter remains frozen", fs=8.4, color=GREEN, weight="bold")

# =============================================================
# (b) How
# =============================================================
PB = 53.0
panel(PB, 2, 99, 95.5, "b", "Method: one linear map per feature stream; all other weights frozen")

# --- text block (system input)
tbx, tby, tbw, tbh = 55.5, 57.0, 8.0, 21.0
box(tbx, tby, tbw, tbh, TXT_F, TXT_E, lw=1.5, r=0.6)
T(tbx + tbw / 2, tby + tbh - 2.0, "Text\nblock", fs=8.4, weight="bold", color="#5E5443")
for k, yy in enumerate(np.linspace(tby + 2.0, tby + tbh - 5.2, 7)[::-1]):
    ax.plot([tbx + 1.2, tbx + tbw - 1.2 - (1.6 if k == 6 else 0)], [yy, yy], color=TXT_E, lw=1.8,
            solid_capstyle="round", zorder=4)
T(tbx + tbw / 2, tby + tbh + 1.6, "input", fs=7.8, color="#5E5443", weight="bold")
arrow((tbx + tbw, 67.0), (65.5, 67.0), lw=1.3, ms=9, color="#5E5443")

# --- new target with five feature taps
tx0, ty0, tw, th = 65.5, 50.0, 10.0, 34.0
box(tx0, ty0, tw, th, TEAL_F, TEAL_E, lw=1.6)
T(tx0 + tw / 2, ty0 + th - 2.2, "New target", fs=9, weight="bold")
T(tx0 + tw - 1.1, ty0 + th - 1.0, "❄", fs=7.5, color=TEAL_E)
ys = [78.0, 72.5, 67.0, 61.5, 56.0]
layers = ["1", "9", "17", "25", "33"]
SX, SY = 100.0, 67.0
for i, (yc, L) in enumerate(zip(ys, layers)):
    ax.add_patch(FancyBboxPatch((tx0 + 1.0, yc - 1.0), tw - 2.0, 2.0, boxstyle="round,pad=0,rounding_size=0.3",
                                fc="white", ec=TEAL_E, lw=0.9, zorder=3))
    T(tx0 + tw / 2, yc, f"layer {L}", fs=6.8, color=TEAL_E)
    ax.add_patch(Circle((tx0 + tw, yc), 0.45, fc=TEAL_E, ec="white", lw=0.8, zorder=6))
    arrow((tx0 + tw + 0.5, yc), (81.0, yc), lw=1.1, ms=8)
    T(78.0, yc + 1.05, rf"$h_{i+1}$", fs=9.5)
    box(81.0, yc - 1.5, 5.6, 3.0, ORG_F, ORG_E, rf"$W_{i+1}$", fs=10.5, lw=1.6, r=0.5)
    arrow((86.6, yc), (89.6, yc), lw=1.1, ms=8)
    box(89.6, yc - 1.5, 5.6, 3.0, BLUE_F, BLUE_E, rf"$F_{i+1}$", fs=10.5, lw=1.2, r=0.5)
    d = np.array([SX - 95.2, SY - yc]); d /= np.linalg.norm(d)
    arrow((95.2, yc), (SX - 1.5 * d[0], SY - 1.5 * d[1]), lw=0.95, ms=7)
T(tx0 + tw / 2, ty0 + 1.5, "5 selected layers", fs=7, color=MUTED)

# RelaySpec highlight around the maps
box(80.1, 53.3, 7.4, 27.4, "none", ORG_E, lw=1.6, ls=DASH, r=0.8, z=1)
T(83.8, 83.3, "RelaySpec\n(ours)", fs=8.4, color=ORG_E, weight="bold")
T(92.4, 83.3, "fusion\n(frozen)", fs=8.4, color=BLUE_E, weight="bold")
T(83.8, 51.4, r"$W_i\in\mathbb{R}^{d_r\times d_t}$", fs=9, color=ORG_E)

ax.add_patch(Circle((SX, SY), 1.5, fc="white", ec=INK, lw=1.3, zorder=5))
T(SX, SY + 0.05, r"$\Sigma$", fs=10.5)
arrow((SX + 1.5, SY), (103.3, SY), lw=1.1, ms=8)
box(103.3, SY - 2.7, 6.4, 5.4, BLUE_F, BLUE_E, "RMS\nNorm", fs=8, lw=1.2, r=0.5)
arrow((109.7, SY), (112.8, SY), lw=1.4, ms=9, color=ORG_E)

# context bar
cb_x, cb_y0, cb_y1 = 112.8, 54.0, 79.0
ax.add_patch(FancyBboxPatch((cb_x, cb_y0), 2.0, cb_y1 - cb_y0, boxstyle="round,pad=0,rounding_size=0.5",
                            fc=ORG_F, ec=ORG_E, lw=1.5, zorder=5))
BOXES.append((cb_x, cb_y0, 2.0, cb_y1 - cb_y0))
T(cb_x + 1.0, cb_y1 + 1.5, r"$\hat c_t$", fs=12, color=ORG_E)
T(cb_x - 0.4, cb_y0 + 1.2, "context", fs=7, color=MUTED, ha="right")

# drafter transformer
dx, dy, dw, dh = 119.0, 52.0, 24.0, 26.0
box(dx, dy, dw, dh, BLUE_F, BLUE_E, lw=1.7)
T(dx + dw / 2, dy + dh - 2.0, "❄ Frozen DFlash drafter", fs=9.3, weight="bold")
lys = [55.6, 59.6, 63.6, 67.6, 71.6]
for ly in lys:
    ax.add_patch(FancyBboxPatch((dx + 2.0, ly - 1.3), dw - 4.0, 2.6, boxstyle="round,pad=0,rounding_size=0.3",
                                fc="white", ec=BLUE_E, lw=0.9, zorder=3))
    T(dx + dw / 2, ly, "attention + MLP", fs=7.2, color=BLUE_E)
    arrow((cb_x + 2.0, ly), (dx + 2.0, ly), lw=0.9, ms=6, color=ORG_E)
T(116.9, 74.3, "K,V", fs=7, color=ORG_E)
# input tokens below, output tokens above
ts, tg = 2.05, 0.35
strip_w = 8 * (ts + tg) - tg
sx_in = dx + (dw - strip_w - 2.0) / 2
tokens(sx_in, 47.0, ["a"] + ["m"] * 7, s=ts, gap=tg, labels=["A"] + ["M"] * 7, fs=6.8)
T(sx_in + strip_w + 1.0, 48.0, "…", fs=10, color=MUTED)
arrow((dx + dw / 2, 49.05), (dx + dw / 2, dy), lw=1.0, ms=7)
T(dx + dw / 2, 44.9, "A = anchor (last accepted token) · M = mask token", fs=7.3, color=MUTED)
tokens(sx_in, 80.8, ["d"] * 8, s=ts, gap=tg, labels=[f"{k+1}" for k in range(8)], fs=6.8)
T(sx_in + strip_w + 1.0, 81.8, "…", fs=10, color=MUTED)
arrow((dx + dw / 2, dy + dh), (dx + dw / 2, 80.8), lw=1.0, ms=7)
T(dx + dw / 2, 88.0, "draft block: 15 proposed tokens", fs=7.6, color=ORG_E, weight="bold")
T(dx + dw / 2, 85.3, "→ verified by the target in parallel (panel c)", fs=7.3, color=MUTED)

# mapped-context equation
T(66.8, 46.2, r"$\hat c_t = N\,(\,\sum_{i=1}^{5} F_i\,W_i\,h_{i,t}\,)$", fs=11.5)
T(66.8, 41.6, "fusion $F_i$ and RMSNorm $N$\ntaken from the original drafter", fs=7.6, color=MUTED)

# ---- Case 1 card ----
c1x, c1y, c1w, c1h = 55.5, 4.0, 46.0, 33.0
box(c1x, c1y, c1w, c1h, "white", ORG_E, lw=1.3)
box(c1x, c1y + c1h - 4.3, c1w, 4.3, ORG_F, ORG_E, lw=0, r=0.8, check=False)
T(c1x + c1w / 2, c1y + c1h - 2.15, "Case 1 · LoRA-fine-tuned target (same width)", fs=9.4,
  weight="bold", color="#9A4E0C")
hx, hy, hs = c1x + 2.5, c1y + 18.0, 7.0
n = 7
for r_ in range(n):
    for c_ in range(n):
        fc = ORG_E if r_ == n - 1 - c_ else "#FFF6EC"
        ax.add_patch(Rectangle((hx + c_ * hs / n, hy + r_ * hs / n), hs / n, hs / n, fc=fc, ec="white",
                               lw=0.4, zorder=4))
T(hx + hs / 2, hy - 1.3, r"init: $W_i = I$", fs=8.3)
T(hx + hs + 2.0, hy + hs - 0.3,
  "Initialized to reproduce the unadapted\ndrafter, then learns a residual correction.\n"
  "Training data: responses generated\nby the LoRA target.", fs=7.9, ha="left", va="top")
ax.plot([c1x + 1.5, c1x + c1w - 1.5], [c1y + 15.0, c1y + 15.0], color="#EEE3D6", lw=0.8, zorder=3)
T(c1x + 2.2, c1y + 12.3, "target tokens", fs=7.4, color=MUTED, ha="left")
T(c1x + 2.2, c1y + 9.3, "draft tokens", fs=7.4, color=MUTED, ha="left")
sx0 = c1x + 12.5
tokens(sx0, c1y + 11.2, ["t"] * 8, s=2.2, gap=0.35, labels=[rf"$y_{k+1}$" for k in range(8)], fs=7)
tokens(sx0, c1y + 8.2, ["ok"] * 4 + ["x"] + ["n"] * 3, s=2.2, gap=0.35,
       labels=["✓"] * 4 + ["✗", "", "", ""])
ax.plot([sx0, sx0 + 5 * 2.55 - 0.35], [c1y + 7.5, c1y + 7.5], color=ORG_E, lw=2.2, zorder=5,
        solid_capstyle="round")
T(sx0 + 2.5 * 2.55 - 0.17, c1y + 6.2, "supervised", fs=7.3, color=ORG_E)
T(sx0 + 6.5 * 2.55 - 0.17, c1y + 6.2, "never verified", fs=7.2, color=MUTED)
T(c1x + 36.3, c1y + 10.6, "supervision stops at\nthe first rejection", fs=7.2, color=MUTED, ha="left")
T(c1x + c1w / 2, c1y + 2.6,
  r"accept-until-fail loss:  $\mathcal{L}_{\mathrm{AUF}} \propto -\sum_{b,j} m_{bj}\,s_{bj}\,\log q_{bj}(y_{bj})$",
  fs=9.0)

# ---- Case 2 card ----
c2x, c2y, c2w, c2h = 104.0, 4.0, 46.0, 33.0
box(c2x, c2y, c2w, c2h, "white", ORG_E, lw=1.3)
box(c2x, c2y + c2h - 4.3, c2w, 4.3, ORG_F, ORG_E, lw=0, r=0.8, check=False)
T(c2x + c2w / 2, c2y + c2h - 2.15, "Case 2 · Replaced target (new size / family)", fs=9.4,
  weight="bold", color="#9A4E0C")
box(c2x + 1.8, c2y + 14.0, 6.8, 9.0, TXT_F, TXT_E, "same\ntext", fs=7.8, lw=1.1, r=0.5, color="#5E5443")
T(c2x + 5.2, c2y + 11.6, "generated by\nthe new target", fs=7.0, color="#5E5443")
box(c2x + 11.5, c2y + 20.0, 9.0, 4.0, TEAL_F, TEAL_E, "new target", fs=7.6, lw=1.2, r=0.5)
box(c2x + 11.5, c2y + 11.0, 9.0, 4.0, GRAY_F, GRAY_E, "original\ntarget", fs=7.0, lw=1.2, r=0.5,
    ls=(0, (3, 2)))
T(c2x + 16.0, c2y + 9.4, "reference only;\nabsent at inference", fs=6.9, color=MUTED)
arrow((c2x + 8.6, c2y + 20.0), (c2x + 11.5, c2y + 22.0), lw=0.9, ms=6)
arrow((c2x + 8.6, c2y + 17.0), (c2x + 11.5, c2y + 13.0), lw=0.9, ms=6)


def vec(x, y, ncell, fc, ec, cw=1.3):
    for k in range(ncell):
        ax.add_patch(Rectangle((x, y + k * cw), cw, cw, fc=fc, ec=ec, lw=0.7, zorder=5))
    BOXES.append((x, y, cw, ncell * cw))
    return y + ncell * cw


vx1 = c2x + 23.5                        # h_i (wide, d_t)
vec(vx1, c2y + 16.0, 7, TEAL_F, TEAL_E)
T(vx1 + 0.65, c2y + 14.8, r"$h_i$", fs=9)
T(vx1 + 0.65, c2y + 26.3, r"$d_t$", fs=7.5, color=MUTED)
arrow((c2x + 20.5, c2y + 22.0), (vx1, c2y + 22.0), lw=0.9, ms=6)
wbx = vx1 + 2.6
box(wbx, c2y + 18.25, 3.2, 2.6, ORG_F, ORG_E, r"$W_i$", fs=8.5, lw=1.3, r=0.4)
arrow((vx1 + 1.3, c2y + 19.55), (wbx, c2y + 19.55), lw=0.8, ms=5)
vx2 = wbx + 4.8
arrow((wbx + 3.2, c2y + 19.55), (vx2, c2y + 19.55), lw=0.8, ms=5)
vec(vx2, c2y + 16.3, 5, ORG_F, ORG_E)
T(vx2 + 0.65, c2y + 14.8, r"$W_ih_i$", fs=8.2)
T(vx2 + 3.3, c2y + 19.55, r"$\approx$", fs=12, color=ORG_E)
vx3 = vx2 + 5.3
vec(vx3, c2y + 16.3, 5, GRAY_F, "#7D8793")
T(vx3 + 0.65, c2y + 23.9, r"$d_r$", fs=7.5, color=MUTED)
T(vx3 + 2.1, c2y + 19.55, r"$h^{(o)}_i$", fs=8.6, ha="left")
# dashed route: original target -> h^(o) (runs underneath the vectors)
yr = c2y + 13.0
ax.plot([c2x + 20.5, vx3 + 0.65], [yr, yr], color="#7D8793", lw=0.9, ls=(0, (3, 2)), zorder=4)
arrow((vx3 + 0.65, yr), (vx3 + 0.65, c2y + 16.3), lw=0.9, ms=6, color="#7D8793")

T(c2x + c2w / 2, c2y + 5.6,
  r"$\mathcal{L}_{\mathrm{MSE}} = \frac{1}{K}\sum_i D(W_ih_i,\,h^{(o)}_i) + D(\hat c,\,c^{(o)})$", fs=10.2)
T(c2x + c2w / 2, c2y + 1.9, "feature and fused-context reconstruction · no backpropagation through the drafter transformer",
  fs=7.3, color=MUTED)

# training-signal arrows
arrow((c1x + 28.3, c1y + c1h), (83.8, 50.2), color=ORG_E, lw=1.5, ls=DASH, ms=10)
T(85.2, 43.0, "gradients update\nonly the maps $W_i$", fs=7.8, color=ORG_E, ha="left")
arrow((cb_x + 1.0, c2y + c2h), (cb_x + 1.0, cb_y0), color=ORG_E, lw=1.5, ls=DASH, ms=10)
T(cb_x - 0.8, 40.4, "loss also matches\nthe fused context", fs=7.8, color=ORG_E, ha="right")

# =============================================================
# (c) Inference
# =============================================================
PC = 154.0
panel(PC, 2, 54.5, 95.5, "c", "Inference: merge, draft & verify, serve")

# --- 1. merge
step_title(PC + 2.5, 88.6, 1, "Merge each map into the fusion (offline, once)", PURP_E, fs=9.4)
my = 78.5
box(PC + 2.6, my, 5.0, 5.0, BLUE_F, BLUE_E, r"$F_i$", fs=10, lw=1.3, r=0.3)
T(PC + 5.1, my - 1.2, r"$d_d{\times}d_r$", fs=7, color=MUTED)
T(PC + 8.9, my + 2.5, r"$\times$", fs=11)
box(PC + 10.8, my + 0.5, 7.0, 4.0, ORG_F, ORG_E, r"$W_i$", fs=10, lw=1.3, r=0.3)
T(PC + 14.3, my - 1.2, r"$d_r{\times}d_t$", fs=7, color=MUTED)
box(PC + 9.9, my - 2.6, 8.8, 9.1, "none", ORG_E, lw=1.4, ls=DASH, r=0.6, z=1)
T(PC + 14.3, my + 7.6, "RelaySpec (ours)", fs=7.4, color=ORG_E, weight="bold")
T(PC + 20.2, my + 2.5, r"$=$", fs=11)
box(PC + 21.8, my + 0.5, 7.5, 4.0, PURP_F, PURP_E, r"$F_iW_i$", fs=9.5, lw=1.3, r=0.3)
T(PC + 25.55, my - 1.2, r"$d_d{\times}d_t$", fs=7, color=MUTED)
T(PC + 31.5, my + 2.5, "single projection;\nno separate map\nat inference", fs=7.5, color=MUTED, ha="left")
gy = 69.8
for k in range(5):
    box(PC + 3.0 + k * 7.4, gy, 7.0, 3.6, PURP_F, PURP_E, rf"$F_{k+1}W_{k+1}$", fs=8.3, lw=1.1, r=0.2)
T(PC + 41.3, gy + 1.8, r"$=\;G$", fs=11, color=PURP_E, ha="left")
arrow((PC + 25.55, my - 2.1), (PC + 25.55, gy + 3.6), lw=0.9, ms=6, color=PURP_E)

# --- 2. draft & check
step_title(PC + 2.5, 64.4, 2, "Draft a block; the target verifies it in parallel", TEAL_E, fs=9.4)
lab_x = PC + 3.0
ts2, tg2 = 2.2, 0.32
st2 = ts2 + tg2
tx = PC + 21.6                      # column 0 = anchor column
rows2 = {"input": 59.3, "draft": 55.9, "verification": 52.5, "next step": 48.3}
for lab, yy in rows2.items():
    T(lab_x, yy + ts2 / 2, lab, fs=7.3, color=MUTED, ha="left")
# text block row: prompt + accepted words, ending in the anchor A (column 0)
box(PC + 10.2, 59.3, tx - 0.35 - (PC + 10.2), ts2, TXT_F, TXT_E,
    "text block", fs=6.8, lw=1.0, r=0.3, color="#5E5443", check=False)
tokens(tx, 59.3, ["a"], s=ts2, gap=tg2, labels=["A"])
T(tx + st2 + 0.3, 59.3 + ts2 / 2, "← last token = anchor A", fs=6.8, color=BLUE_E, ha="left")
# draft row: anchor + guesses
tokens(tx, 55.9, ["a"] + ["d"] * 11, s=ts2, gap=tg2, labels=["A"] + [""] * 11)
tokens(tx, 52.5, ["n"] + ["ok"] * 7 + ["x"] + ["n"] * 3, s=ts2, gap=tg2,
       labels=[""] + ["\u2713"] * 7 + ["\u2717", "", "", ""])
tokens(tx + st2, 48.3, ["ok"] * 7 + ["fix"] + ["d"] * 3, s=ts2, gap=tg2, labels=[""] * 7 + ["A", "", "", ""])
T(tx + 8 * st2 + ts2 / 2, 46.8, "correction token becomes the new anchor",
  fs=6.9, color=BLUE_E)
T(PC + 27.25, 43.0, "15 tokens are drafted in one pass and verified in one target forward pass;\n"
  "accepted tokens + the correction extend the text block; output distribution preserved",
  fs=6.9, color=MUTED)

# --- 3. many LoRA targets
step_title(PC + 2.5, 37.4, 3, "Multi-LoRA serving with one shared drafter", BLUE_E, fs=9.4)
names = ["math", "KiCad", "code"]
bys = [30.5, 23.5, 16.5]
for nm, yb in zip(names, bys):
    box(PC + 3.0, yb - 2.3, 12.0, 4.6, TEAL_F, TEAL_E, f"{nm} LoRA\nrequest", fs=6.8, r=0.4, lw=1.0)
    arrow((PC + 15.0, yb), (PC + 18.4, yb), lw=1.0, ms=7)
    box(PC + 18.4, yb - 1.8, 6.4, 3.6, PURP_F, PURP_E, r"$G$", fs=10, r=0.4, lw=1.2)
    arrow((PC + 24.8, yb), (PC + 31.5, 23.5), lw=1.0, ms=7)
box(PC + 17.4, 13.3, 8.4, 20.6, "none", ORG_E, lw=1.4, ls=DASH, r=0.6, z=1)
T(PC + 21.6, 10.2, "RelaySpec: one\nmerged projection\nper target", fs=7.2, color=ORG_E)
net(PC + 31.5, 13.8, 20.0, 20.6, BLUE_F, BLUE_E, "Shared frozen drafter", nl=5, lab_fs=8.3,
    bar_label="attention + MLP")
T(PC + 41.5, 11.9, "5 layers · single copy in GPU memory", fs=7.2, color=MUTED)
T(PC + 41.5, 6.9, "each request selects its own $G$;\ndrafter weights are shared and fixed", fs=7.2, color=MUTED)


# =============================================================
# Overlap checker
# =============================================================
def check():
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    inv = ax.transData.inverted()
    texts = [t for t in ax.texts if t.get_text().strip()]
    bbs = []
    for t in texts:
        bb = t.get_window_extent(rend)
        (x0, y0), (x1, y1) = inv.transform([[bb.x0, bb.y0], [bb.x1, bb.y1]])
        bbs.append((x0, y0, x1, y1, t.get_text().replace("\n", " ")[:40]))
    probs = []
    pad = 0.15
    for i in range(len(bbs)):
        a = bbs[i]
        for j in range(i + 1, len(bbs)):
            b = bbs[j]
            if a[0] < b[2] - pad and b[0] < a[2] - pad and a[1] < b[3] - pad and b[1] < a[3] - pad:
                probs.append(f"TEXT/TEXT  '{a[4]}'  x  '{b[4]}'")
    for a in bbs:
        for (x, y, w, h) in BOXES:
            inside = a[0] >= x - pad and a[2] <= x + w + pad and a[1] >= y - pad and a[3] <= y + h + pad
            apart = a[2] <= x + pad or a[0] >= x + w - pad or a[3] <= y + pad or a[1] >= y + h - pad
            if not inside and not apart:
                probs.append(f"TEXT/BOX   '{a[4]}'  crosses box at ({x:.1f},{y:.1f},{w:.1f},{h:.1f})")
        for (cx, cy, r) in CIRCLES:
            nx = min(max(cx, a[0]), a[2]); ny = min(max(cy, a[1]), a[3])
            if (nx - cx) ** 2 + (ny - cy) ** 2 < r ** 2 and not (a[0] > cx - r and a[2] < cx + r):
                probs.append(f"TEXT/CIRC  '{a[4]}'")
    for arr in ARROWS:
        paths, _ = arr._get_path_in_displaycoord()
        pts = np.vstack([p.interpolated(30).vertices for p in paths])
        pts = inv.transform(pts)
        for a in bbs:
            m = (pts[:, 0] > a[0] + 0.1) & (pts[:, 0] < a[2] - 0.1) & (pts[:, 1] > a[1] + 0.1) & (pts[:, 1] < a[3] - 0.1)
            if m.any():
                probs.append(f"ARROW/TEXT '{a[4]}'")
    for (cx, cy, r) in CIRCLES:
        for (x, y, w, h) in BOXES:
            nx = min(max(cx, x), x + w); ny = min(max(cy, y), y + h)
            if (nx - cx) ** 2 + (ny - cy) ** 2 < r ** 2 and not (x <= cx - r and cx + r <= x + w and y <= cy - r and cy + r <= y + h):
                if not (w > 40):   # panel backgrounds contain the circles
                    probs.append(f"CIRC/BOX   circle ({cx:.1f},{cy:.1f}) x box ({x:.1f},{y:.1f},{w:.1f},{h:.1f})")
    for i in range(len(BOXES)):
        x, y, w, h = BOXES[i]
        for j in range(i + 1, len(BOXES)):
            X, Y, Ww, Hh = BOXES[j]
            inter = x < X + Ww and X < x + w and y < Y + Hh and Y < y + h
            a_in_b = x >= X and y >= Y and x + w <= X + Ww and y + h <= Y + Hh
            b_in_a = X >= x and Y >= y and X + Ww <= x + w and Y + Hh <= y + h
            if inter and not a_in_b and not b_in_a:
                probs.append(f"BOX/BOX    ({x:.1f},{y:.1f},{w:.1f},{h:.1f}) x ({X:.1f},{Y:.1f},{Ww:.1f},{Hh:.1f})")
    # everything within canvas
    for a in bbs:
        if a[0] < 0.3 or a[2] > W - 0.3 or a[1] < 0.3 or a[3] > H - 0.3:
            probs.append(f"OUTSIDE    '{a[4]}'")
    print("\n".join(probs) if probs else "no overlaps found")
    return probs


if "--check" in sys.argv:
    check()

out = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("--") else "."
fig.savefig(f"{out}/relayspec_overview_v2.pdf", bbox_inches="tight", pad_inches=0.08)
fig.savefig(f"{out}/relayspec_overview_v2.png", dpi=300, bbox_inches="tight", pad_inches=0.08)
print("saved")
