"""Charts for the X/Twitter thread. All numbers are read from result files or the
verified run logs below. Light theme, reference dataviz palette."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "images"
INK, INK2, GRID, AXIS, SURF = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#ffffff"
BLUE, ORANGE, AQUA, RED = "#257de0", "#f47230", "#00b894", "#ec4647"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 13, "text.color": INK,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": SURF,
    "axes.facecolor": SURF, "savefig.facecolor": SURF,
})


def title(fig, main, sub):
    fig.text(0.02, 0.965, main, fontsize=19, weight="bold", color=INK, va="top")
    fig.text(0.02, 0.905, sub, fontsize=12.5, color=INK2, va="top")


def foot(fig, text):
    fig.text(0.02, 0.02, text, fontsize=10, color=INK2, va="bottom")


# ---- 1. Heatmap: loop settings x models, ARC-Easy acc_norm delta ----------
MODELS = [("Qwen3-0.6B-Base", "Qwen3-0.6B base"), ("Qwen3-1.7B", "Qwen3-1.7B"),
          ("Qwen3-4B", "Qwen3-4B"), ("Qwen3.5-0.8B-Base", "Qwen3.5-0.8B base"),
          ("Qwen3.5-2B-Base", "Qwen3.5-2B base"), ("Qwen3.5-4B-Base", "Qwen3.5-4B base"),
          ("Qwen3.5-9B-Base", "Qwen3.5-9B base"), ("Nemotron-Nano-9B-v2-Base", "Nemotron-Nano-9B-v2")]
ARMS = [("mid", "middle\n(paper)"), ("early", "early"), ("late", "late"), ("mid_1layer", "1 layer"),
        ("mid_2xwide", "2x wider"), ("mid_a025_k2", "half\nstep"), ("mid_a025_k4", "4 small\nsteps"),
        ("attn_only_mid", "attention\nonly")]
grid, sig = [], []
for f, _ in MODELS:
    arms = json.load(open(ROOT / f"results/sweep/{f}.json"))["tasks"]["arc_easy"]["arms"]
    row, srow = [], []
    for a, _ in ARMS:
        if a in arms:
            s = arms[a]["vs_baseline"]["acc_norm"]
            row.append(s["delta_pp"]); lo, hi = s["ci95_pp"]; srow.append(lo > 0 or hi < 0)
        else:
            row.append(float("nan")); srow.append(False)
    grid.append(row); sig.append(srow)

cmap = LinearSegmentedColormap.from_list("div", [RED, "#efefef", BLUE])
fig, ax = plt.subplots(figsize=(12, 7.2))
fig.subplots_adjust(left=0.19, right=0.97, top=0.78, bottom=0.18)
im = ax.imshow(grid, cmap=cmap, norm=TwoSlopeNorm(vcenter=0, vmin=-5, vmax=5), aspect="auto")
for i, row in enumerate(grid):
    for j, v in enumerate(row):
        if v != v:
            ax.text(j, i, "n/a", ha="center", va="center", color=INK2, fontsize=11)
            continue
        txt = f"{v:+.1f}" + ("*" if sig[i][j] else "")
        ax.text(j, i, txt, ha="center", va="center", fontsize=12,
                color="#ffffff" if abs(v) > 3 else INK, weight="bold" if sig[i][j] else "normal")
ax.set_xticks(range(len(ARMS)), [a[1] for a in ARMS], fontsize=11.5)
ax.set_yticks(range(len(MODELS)), [m[1] for m in MODELS], fontsize=12)
ax.tick_params(length=0); [s.set_visible(False) for s in ax.spines.values()]
ax.set_xticks([x - .5 for x in range(1, len(ARMS))], minor=True)
ax.set_yticks([y - .5 for y in range(1, len(MODELS))], minor=True)
ax.grid(which="minor", color=SURF, linewidth=2); ax.tick_params(which="minor", length=0)
title(fig, "Training-free layer looping: only the original model gains reliably",
      "ARC-Easy, change in length-normalized accuracy vs. no loop (percentage points). Blue = better, red = worse.")
foot(fig, "* = 95% paired-bootstrap CI excludes 0 (n=2,376). Settings chosen on this test set, so single wins are hypotheses.\n"
          "n/a: 'attention only' applies to hybrid models (all Qwen3 layers are attention).")
fig.savefig(OUT / "1_loop_heatmap.png", dpi=160); plt.close(fig)

# ---- 2. Held-out check: picked on ARC, tested on PIQA + HellaSwag ----------
CANDS = [("Qwen3-0.6B-Base", "mid_2xwide", "Qwen3-0.6B\n2x wider"),
         ("Qwen3.5-4B-Base", "mid_a025_k2", "Qwen3.5-4B\nhalf step"),
         ("Qwen3.5-9B-Base", "mid_a025_k2", "Qwen3.5-9B\nhalf step"),
         ("Nemotron-Nano-9B-v2-Base", "early", "Nemotron-9B\nearly loop")]
TASKS = [("arc_easy", "sweep", "ARC-Easy (where it was picked)", BLUE),
         ("piqa", "holdout", "PIQA (held out)", ORANGE),
         ("hellaswag", "holdout", "HellaSwag (held out)", AQUA)]
fig, ax = plt.subplots(figsize=(12, 7))
fig.subplots_adjust(left=0.08, right=0.98, top=0.78, bottom=0.14)
w = 0.25
for k, (task, src, label, col) in enumerate(TASKS):
    xs, ys, lo, hi = [], [], [], []
    for i, (f, arm, _) in enumerate(CANDS):
        s = json.load(open(ROOT / f"results/{src}/{f}.json"))["tasks"][task]["arms"][arm]["vs_baseline"]["acc_norm"]
        xs.append(i + (k - 1) * w); ys.append(s["delta_pp"])
        lo.append(s["delta_pp"] - s["ci95_pp"][0]); hi.append(s["ci95_pp"][1] - s["delta_pp"])
    ax.bar(xs, ys, width=w - 0.03, color=col, label=label, zorder=2)
    ax.errorbar(xs, ys, yerr=[lo, hi], fmt="none", ecolor=INK2, elinewidth=1.3, capsize=3, zorder=3)
ax.axhline(0, color=AXIS, linewidth=1.2, zorder=1)
ax.set_xticks(range(len(CANDS)), [c[2] for c in CANDS], fontsize=12.5)
ax.set_ylabel("Δ accuracy vs. no loop (pp)")
ax.yaxis.grid(True, color=GRID, linewidth=1); ax.set_axisbelow(True)
ax.legend(frameon=False, loc="upper right", fontsize=11.5)
ax.annotate("only one holds up", xy=(3, 1.6), xytext=(2.35, 4.2), fontsize=12, color=INK,
            arrowprops=dict(arrowstyle="->", color=INK2))
title(fig, "Most 'wins' vanish on tasks they weren't picked on",
      "Best looping setting per model, chosen on ARC, then re-tested on PIQA and HellaSwag. Bars show 95% CIs.")
foot(fig, "PIQA: full 1,838-question val set. HellaSwag: fixed 2,000-question sample. Paired bootstrap vs. the same model without looping.")
fig.savefig(OUT / "2_holdout.png", dpi=160); plt.close(fig)

# ---- 3. Assembly runtimes vs memory-bandwidth ceiling ----------------------
# From verified runs on the DGX Spark CPU (Grace). Read bandwidth peak ~104 GB/s
# measured with an idle GPU. Nemotron numbers were taken with a GPU job running.
ROWS = [  # label, tok/s low, tok/s high (run-to-run range), ceiling tok/s
    ("qwen3.s  Qwen3-0.6B  bf16, 1 core", 28.0, 28.0, 34.4 / 1.19),
    ("qwen3.s  Qwen3-0.6B  bf16, 10 cores", 88.1, 88.1, 104 / 1.19),
    ("nemotron.s  9B  bf16, 10 cores", 6.1, 6.1, 104 / 16.6),
    ("nemotron.s  9B  + loop", 5.5, 5.5, 104 / 18.7),
    ("nemotron.s  9B  int8", 8.1, 13.0, 104 / 8.3),
]
fig, ax = plt.subplots(figsize=(12, 6.6))
fig.subplots_adjust(left=0.36, right=0.95, top=0.76, bottom=0.21)
ys = list(range(len(ROWS))[::-1])
lo = [r[1] / r[3] * 100 for r in ROWS]
hi = [min(r[2] / r[3], 1.06) * 100 for r in ROWS]
ax.barh(ys, [100] * len(ROWS), height=0.58, color="#efefef", zorder=1)
ax.barh(ys, hi, height=0.58, color="#84b9f3", zorder=2)          # range top (lighter)
ax.barh(ys, lo, height=0.58, color=BLUE, zorder=3)
for y, r, p in zip(ys, ROWS, lo):
    val = f"{r[1]:g}" if r[1] == r[2] else f"{r[1]:g}–{r[2]:g}"
    ax.text(2, y, f"{val} tok/s  (ceiling ≈ {r[3]:.1f})", va="center", fontsize=12,
            color="#ffffff", zorder=4)
ax.set_yticks(list(ys), [r[0] for r in ROWS], fontsize=12)
ax.set_xlim(0, 110); ax.set_xticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
ax.axvline(100, color=INK2, linestyle=(0, (3, 3)), linewidth=1.2)
ax.set_xlabel("share of the memory-bandwidth ceiling (bytes per token ÷ measured read bandwidth)")
ax.tick_params(axis="y", length=0); ax.spines["left"].set_visible(False)
title(fig, "Hand-written ARM64 assembly, no libc, hits the memory wall",
      "Token-exact vs PyTorch fp32 (Qwen3: 240/240 tokens, Nemotron + loop: 96/96). CPU only, DGX Spark Grace.")
foot(fig, "Ceiling = measured CPU read bandwidth (34 GB/s one core, ~104 GB/s all cores) ÷ weight bytes per token; best runs reached ~116 GB/s.\n"
          "Nemotron runs were measured with a GPU job active (preliminary); int8 bar shows the run-to-run range.")
fig.savefig(OUT / "3_asm_roofline.png", dpi=160); plt.close(fig)

