from __future__ import annotations

from pathlib import Path
import shutil
import zipfile

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, FancyArrowPatch
from matplotlib.lines import Line2D

# -----------------------------------------------------------------------------
# PATHS
# -----------------------------------------------------------------------------
# Colab default. The script also auto-detects the folder if this exact path
# does not exist.
DEFAULT_RESULT_DIR = Path(
    "/content/drive/MyDrive/Paper1_KG_Colab_NewRun/results_smooth_corrected"
)


def find_result_dir() -> Path:
    if DEFAULT_RESULT_DIR.exists():
        return DEFAULT_RESULT_DIR

    roots = [Path("/content/drive/MyDrive"), Path.cwd(), Path("/content")]
    required = {
        "bootstrap_ci.csv",
        "paired_prompt_comparison.csv",
        "material_stratified_scores.csv",
        "quality_summary.csv",
    }
    for root in roots:
        if not root.exists():
            continue
        for candidate in root.rglob("results_smooth_corrected"):
            if required.issubset({p.name for p in candidate.glob("*.csv")}):
                return candidate
    raise FileNotFoundError(
        "Could not locate results_smooth_corrected with the required CSV files."
    )


RESULT_DIR = find_result_dir()
OUT_DIR = RESULT_DIR / "mandatory_figures_revised"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# -----------------------------------------------------------------------------
# DATA
# -----------------------------------------------------------------------------
bootstrap = pd.read_csv(RESULT_DIR / "bootstrap_ci.csv")
paired = pd.read_csv(RESULT_DIR / "paired_prompt_comparison.csv")
material = pd.read_csv(RESULT_DIR / "material_stratified_scores.csv")
quality = pd.read_csv(RESULT_DIR / "quality_summary.csv")

MODEL_ORDER = ["gemma3:270m", "qwen3:0.6b", "smollm2:1.7b", "qwen3:1.7b"]
STYLE_ORDER = ["naive", "engineered"]
MATERIAL_ORDER = ["MOF", "COF", "HOF"]

MODEL_LABEL = {
    "gemma3:270m": "Gemma3-270M",
    "qwen3:0.6b": "Qwen3-0.6B",
    "smollm2:1.7b": "SmolLM2-1.7B",
    "qwen3:1.7b": "Qwen3-1.7B",
}
STYLE_LABEL = {"naive": "Naive", "engineered": "Engineered"}

MODEL_COLORS = {
    "gemma3:270m": "#4C78A8",
    "qwen3:0.6b": "#F58518",
    "smollm2:1.7b": "#54A24B",
    "qwen3:1.7b": "#E45756",
}
PROMPT_COLORS = {"naive": "#5B6B7A", "engineered": "#D9822B"}

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 9,
        "figure.dpi": 120,
        "savefig.dpi": 600,
    }
)


def save_figure(fig: plt.Figure, stem: str) -> None:
    fig.savefig(OUT_DIR / f"{stem}.png", bbox_inches="tight", facecolor="white")
    fig.savefig(OUT_DIR / f"{stem}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)


# -----------------------------------------------------------------------------
# FIGURE 1: UPDATED METHODOLOGY FLOW (same three-phase visual logic as paper)
# -----------------------------------------------------------------------------
def add_panel(ax, x, y, w, h, title, facecolor, edgecolor):
    panel = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.008,rounding_size=0.015",
        linewidth=1.25,
        edgecolor=edgecolor,
        facecolor=facecolor,
        transform=ax.transAxes,
        zorder=0,
    )
    ax.add_patch(panel)
    ax.text(
        x + 0.018, y + h - 0.028, title,
        transform=ax.transAxes,
        ha="left", va="top",
        fontsize=10.5, fontweight="bold", color="#1F2933", zorder=5,
    )


def add_box(ax, x, y, w, h, title, body, edge="#4A5568", face="#FFFFFF", title_color="#172B4D"):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.012,rounding_size=0.012",
        linewidth=1.15,
        edgecolor=edge,
        facecolor=face,
        transform=ax.transAxes,
        zorder=3,
    )
    ax.add_patch(box)
    ax.text(
        x + w / 2, y + h * 0.67, title,
        transform=ax.transAxes,
        ha="center", va="center",
        fontsize=9.6, fontweight="bold", color=title_color,
        zorder=4,
    )
    ax.text(
        x + w / 2, y + h * 0.32, body,
        transform=ax.transAxes,
        ha="center", va="center",
        fontsize=8.2, color="#263238", linespacing=1.25,
        zorder=4,
    )
    return (x, y, w, h)


def connect(ax, src, dst, *, color="#38444D", lw=1.25, branch_y=None):
    sx, sy, sw, sh = src
    dx, dy, dw, dh = dst
    start = (sx + sw / 2, sy)
    end = (dx + dw / 2, dy + dh)
    if branch_y is None:
        arrow = FancyArrowPatch(
            start, end,
            transform=ax.transAxes,
            arrowstyle="-|>", mutation_scale=10,
            linewidth=lw, color=color,
            connectionstyle="arc3,rad=0",
            zorder=2,
        )
        ax.add_patch(arrow)
    else:
        # Orthogonal connector that never crosses a box label.
        ax.plot([start[0], start[0]], [start[1], branch_y], transform=ax.transAxes,
                color=color, lw=lw, zorder=1)
        ax.plot([start[0], end[0]], [branch_y, branch_y], transform=ax.transAxes,
                color=color, lw=lw, zorder=1)
        arrow = FancyArrowPatch(
            (end[0], branch_y), end,
            transform=ax.transAxes,
            arrowstyle="-|>", mutation_scale=10,
            linewidth=lw, color=color,
            zorder=2,
        )
        ax.add_patch(arrow)


fig, ax = plt.subplots(figsize=(7.25, 10.4))
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.axis("off")

# Phase panels
add_panel(ax, 0.035, 0.705, 0.93, 0.255, "PHASE 1 - DATA PREPARATION", "#F6F7F9", "#667085")
add_panel(ax, 0.035, 0.425, 0.93, 0.235, "PHASE 2 - PROMPTING & INFERENCE", "#EEF5FB", "#4F7EA8")
add_panel(ax, 0.035, 0.035, 0.93, 0.350, "PHASE 3 - EVALUATION", "#F1F8F3", "#5B8C62")

# Phase 1 boxes
p1a = add_box(ax, 0.20, 0.845, 0.60, 0.060,
              "KG-FM Paired Literature Corpus",
              "MOF, COF, and HOF abstracts\nwith Qwen2-72B-derived reference triples")
p1b = add_box(ax, 0.20, 0.770, 0.60, 0.060,
              "Material-Specific Corpus Matching",
              "Separate archives and identifiers;\nduplicate and cross-class overlap checks")
p1c = add_box(ax, 0.20, 0.695, 0.60, 0.060,
              "Central-Topic Selection and Audit",
              "40 abstracts per class = 120 total;\ntitle/opening-abstract verification; frozen dataset + SHA-256")
connect(ax, p1a, p1b)
connect(ax, p1b, p1c)

# Phase 2 branch and merge
p2n = add_box(ax, 0.105, 0.515, 0.33, 0.070,
              "Naive Zero-Shot Prompt",
              "Direct extraction instruction\nwith the required JSON schema",
              edge="#7B8794", face="#FFFFFF")
p2e = add_box(ax, 0.565, 0.515, 0.33, 0.070,
              "Engineered Zero-Shot Prompt",
              "Detailed constraints + schema guidance;\nno demonstrations or few-shot examples",
              edge="#178F8F", face="#E8FAF8")
p2i = add_box(ax, 0.195, 0.440, 0.61, 0.058,
              "Local Small-Model Inference via Ollama",
              "Gemma3-270M, Qwen3-0.6B, SmolLM2-1.7B, Qwen3-1.7B\n120 abstracts x 2 prompts x 4 models = 960 deterministic runs")
# route from Phase 1 output down into both prompt branches
connect(ax, p1c, p2n, branch_y=0.600)
connect(ax, p1c, p2e, branch_y=0.600)
connect(ax, p2n, p2i, branch_y=0.505)
connect(ax, p2e, p2i, branch_y=0.505)

# Phase 3 boxes
p3a = add_box(ax, 0.18, 0.285, 0.64, 0.052,
              "Structured Output Validation and Primary Light Cleaning",
              "Schema/container checks; remove obvious garbage and exact duplicates")
p3b = add_box(ax, 0.18, 0.215, 0.64, 0.052,
              "Semantic Triple Matching",
              "all-MiniLM-L6-v2 embeddings + Hungarian one-to-one assignment")
p3c = add_box(ax, 0.18, 0.145, 0.64, 0.052,
              "Primary Performance Evaluation",
              "Precision, recall, and F1 at 0.75; sensitivity at 0.70, 0.80, and 0.85")
p3d = add_box(ax, 0.18, 0.072, 0.64, 0.055,
              "Uncertainty, Paired Tests, and Evidence Audit",
              "5,000 bootstrap CIs; paired Wilcoxon + Holm correction;\nconservative evidence-grounding diagnostic")
connect(ax, p2i, p3a)
connect(ax, p3a, p3b)
connect(ax, p3b, p3c)
connect(ax, p3c, p3d)

fig.subplots_adjust(left=0.025, right=0.975, bottom=0.025, top=0.945)
fig.suptitle("Updated Evaluation Pipeline", fontsize=14, fontweight="bold", y=0.985)
save_figure(fig, "figure_01_updated_methodology")

# -----------------------------------------------------------------------------
# FIGURE 2: HORIZONTAL F1 DOT-WHISKER (no rotated or overlapping labels)
# -----------------------------------------------------------------------------
b = bootstrap.copy()
b["model"] = pd.Categorical(b["model"], MODEL_ORDER, ordered=True)
b["style"] = pd.Categorical(b["style"], STYLE_ORDER, ordered=True)
b = b.sort_values(["model", "style"])

fig, ax = plt.subplots(figsize=(7.25, 4.6))
ybase = np.arange(len(MODEL_ORDER))[::-1]
offsets = {"naive": 0.13, "engineered": -0.13}
markers = {"naive": "o", "engineered": "s"}

for style in STYLE_ORDER:
    sub = b[b["style"] == style].set_index("model").loc[MODEL_ORDER]
    y = ybase + offsets[style]
    mean = sub["mean_f1"].to_numpy()
    lo = sub["ci95_low"].to_numpy()
    hi = sub["ci95_high"].to_numpy()
    ax.errorbar(
        mean, y,
        xerr=[mean - lo, hi - mean],
        fmt=markers[style], ms=6.5, capsize=3.5, elinewidth=1.4,
        color=PROMPT_COLORS[style], label=STYLE_LABEL[style], zorder=3,
    )
    for xv, yv in zip(mean, y):
        ax.text(xv + 0.008, yv, f"{xv:.3f}", va="center", ha="left", fontsize=8.5)

ax.set_yticks(ybase)
ax.set_yticklabels([MODEL_LABEL[m] for m in MODEL_ORDER])
ax.set_xlim(0.05, 0.34)
ax.set_xlabel("Primary F1 at similarity threshold 0.75")
ax.set_title("Primary F1 with 95% Bootstrap Confidence Intervals")
ax.grid(axis="x", alpha=0.25)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.02), ncol=2, frameon=False)
for spine in ["top", "right"]:
    ax.spines[spine].set_visible(False)
fig.tight_layout()
save_figure(fig, "figure_02_f1_bootstrap_ci_revised")

# -----------------------------------------------------------------------------
# FIGURE 3: HORIZONTAL DUMBBELL PROMPT EFFECT
# -----------------------------------------------------------------------------
p = paired.copy()
p["model"] = pd.Categorical(p["model"], MODEL_ORDER, ordered=True)
p = p.sort_values("model").set_index("model").loc[MODEL_ORDER]

fig, ax = plt.subplots(figsize=(7.25, 4.55))
y = np.arange(len(MODEL_ORDER))[::-1]
for yi, model in zip(y, MODEL_ORDER):
    row = p.loc[model]
    n = row["naive_mean_f1"]
    e = row["engineered_mean_f1"]
    ax.plot([n, e], [yi, yi], color="#9AA5B1", lw=2.4, zorder=1)
    ax.scatter(n, yi, s=52, color=PROMPT_COLORS["naive"], marker="o", zorder=3)
    ax.scatter(e, yi, s=58, color=PROMPT_COLORS["engineered"], marker="s", zorder=3)
    # numeric labels positioned away from the connector line
    if e >= n:
        ax.text(n - 0.007, yi - 0.17, f"{n:.3f}", ha="right", va="center", fontsize=8.5)
        ax.text(e + 0.007, yi + 0.17, f"{e:.3f}", ha="left", va="center", fontsize=8.5)
    else:
        ax.text(n + 0.007, yi + 0.17, f"{n:.3f}", ha="left", va="center", fontsize=8.5)
        ax.text(e - 0.007, yi - 0.17, f"{e:.3f}", ha="right", va="center", fontsize=8.5)
    delta = row["mean_difference"]
    ax.text(0.347, yi, f"Delta = {delta:+.3f}", ha="right", va="center", fontsize=8.5, color="#374151")
    if row["wilcoxon_p_holm"] < 0.05:
        ax.text(max(n, e) + 0.022, yi, "*", ha="center", va="center", fontsize=16, fontweight="bold")

ax.set_yticks(y)
ax.set_yticklabels([MODEL_LABEL[m] for m in MODEL_ORDER])
ax.set_xlim(0.06, 0.355)
ax.set_xlabel("Mean primary F1 at threshold 0.75")
ax.set_title("Effect of Engineered Zero-Shot Prompting")
ax.grid(axis="x", alpha=0.25)
legend = [
    Line2D([0], [0], marker="o", linestyle="", color=PROMPT_COLORS["naive"], label="Naive", markersize=7),
    Line2D([0], [0], marker="s", linestyle="", color=PROMPT_COLORS["engineered"], label="Engineered", markersize=7),
]
ax.legend(handles=legend, loc="upper center", bbox_to_anchor=(0.5, 1.02), ncol=2, frameon=False)
ax.text(0.00, -0.16, "* Holm-adjusted p < 0.05", transform=ax.transAxes, fontsize=8.5)
for spine in ["top", "right"]:
    ax.spines[spine].set_visible(False)
fig.tight_layout()
save_figure(fig, "figure_03_prompt_effect_revised")

# -----------------------------------------------------------------------------
# FIGURE 4: MATERIAL-WISE HEATMAP
# -----------------------------------------------------------------------------
m = material.copy()
m["model"] = pd.Categorical(m["model"], MODEL_ORDER, ordered=True)
m["style"] = pd.Categorical(m["style"], STYLE_ORDER, ordered=True)
m["material"] = pd.Categorical(m["material"], MATERIAL_ORDER, ordered=True)
pivot = m.pivot(index=["model", "style"], columns="material", values="primary_whole_f1_t075")
pivot = pivot.reindex(pd.MultiIndex.from_product([MODEL_ORDER, STYLE_ORDER], names=["model", "style"]))
pivot = pivot[MATERIAL_ORDER]

row_labels = [f"{MODEL_LABEL[mo]} - {STYLE_LABEL[st]}" for mo, st in pivot.index]
data = pivot.to_numpy()

fig, ax = plt.subplots(figsize=(7.25, 5.45))
im = ax.imshow(data, cmap="viridis", aspect="auto", vmin=0.07, vmax=0.37)
ax.set_xticks(np.arange(3))
ax.set_xticklabels(MATERIAL_ORDER)
ax.set_yticks(np.arange(len(row_labels)))
ax.set_yticklabels(row_labels)
ax.set_title("Material-Stratified Primary F1 at Threshold 0.75")

threshold = (np.nanmin(data) + np.nanmax(data)) / 2
for i in range(data.shape[0]):
    for j in range(data.shape[1]):
        val = data[i, j]
        ax.text(j, i, f"{val:.3f}", ha="center", va="center",
                color="white" if val < threshold else "black", fontsize=9, fontweight="bold")

cbar = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.035)
cbar.set_label("Primary F1")
ax.tick_params(axis="both", length=0)
fig.tight_layout()
save_figure(fig, "figure_04_material_heatmap_revised")

# -----------------------------------------------------------------------------
# FIGURE 5: RELIABILITY AND NON-EMPTY COVERAGE
# -----------------------------------------------------------------------------
q = quality.copy()
q["model"] = pd.Categorical(q["model"], MODEL_ORDER, ordered=True)
q["style"] = pd.Categorical(q["style"], STYLE_ORDER, ordered=True)
q = q.sort_values(["model", "style"]).reset_index(drop=True)
q["condition"] = [f"{MODEL_LABEL[m]} - {STYLE_LABEL[s]}" for m, s in zip(q["model"], q["style"])]
q["schema_pct"] = q["schema_container_valid_rate"] * 100
q["nonempty_pct"] = (1 - q["zero_primary_output_rate"]) * 100

fig, ax = plt.subplots(figsize=(7.25, 5.5))
y = np.arange(len(q))[::-1]
h = 0.34
ax.barh(y + h/2, q["schema_pct"], height=h, color="#4C78A8", label="Schema-valid output")
ax.barh(y - h/2, q["nonempty_pct"], height=h, color="#F58518", label="At least one primary triple")
for yi, sv, nv in zip(y, q["schema_pct"], q["nonempty_pct"]):
    ax.text(min(sv + 1.0, 101.5), yi + h/2, f"{sv:.1f}%", va="center", fontsize=8.2)
    ax.text(min(nv + 1.0, 101.5), yi - h/2, f"{nv:.1f}%", va="center", fontsize=8.2)
ax.set_yticks(y)
ax.set_yticklabels(q["condition"])
ax.set_xlim(0, 106)
ax.set_xlabel("Rate (%)")
ax.set_title("Structured-Output Reliability and Non-Empty Extraction Coverage")
ax.grid(axis="x", alpha=0.25)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.02), ncol=2, frameon=False)
for spine in ["top", "right"]:
    ax.spines[spine].set_visible(False)
fig.tight_layout()
save_figure(fig, "figure_05_reliability_coverage_revised")

# -----------------------------------------------------------------------------
# FIGURE 6: EFFICIENCY VS F1 WITHOUT TEXT COLLISIONS
# -----------------------------------------------------------------------------
eff = quality.merge(bootstrap[["model", "style", "mean_f1"]], on=["model", "style"], how="inner")
fig, ax = plt.subplots(figsize=(7.25, 4.8))

for model in MODEL_ORDER:
    sub = eff[eff["model"] == model].set_index("style").loc[STYLE_ORDER]
    ax.plot(sub["mean_elapsed_seconds"], sub["mean_f1"], color=MODEL_COLORS[model], lw=1.2, alpha=0.65, zorder=1)
    for style in STYLE_ORDER:
        row = sub.loc[style]
        marker = "o" if style == "naive" else "s"
        ax.scatter(row["mean_elapsed_seconds"], row["mean_f1"], s=62,
                   color=MODEL_COLORS[model], marker=marker,
                   edgecolor="white", linewidth=0.7, zorder=3)

ax.set_xlabel("Mean inference time per sample (seconds)")
ax.set_ylabel("Primary F1 at threshold 0.75")
ax.set_title("Performance-Efficiency Trade-off")
ax.grid(alpha=0.25)

model_handles = [Line2D([0], [0], marker="o", linestyle="", color=c, label=MODEL_LABEL[m], markersize=7)
                 for m, c in MODEL_COLORS.items()]
prompt_handles = [
    Line2D([0], [0], marker="o", linestyle="", color="#444444", label="Naive", markersize=7),
    Line2D([0], [0], marker="s", linestyle="", color="#444444", label="Engineered", markersize=7),
]
leg1 = ax.legend(handles=model_handles, title="Model", loc="upper left", frameon=False)
ax.add_artist(leg1)
ax.legend(handles=prompt_handles, title="Prompt", loc="lower right", frameon=False)
for spine in ["top", "right"]:
    ax.spines[spine].set_visible(False)
fig.tight_layout()
save_figure(fig, "figure_06_efficiency_vs_f1_revised")

# -----------------------------------------------------------------------------
# README + ZIP PACKAGE
# -----------------------------------------------------------------------------
readme = OUT_DIR / "README.txt"
readme.write_text(
    "Revised mandatory figures for Paper 1.\n"
    "Each figure is supplied as 600-dpi PNG and vector PDF.\n\n"
    "1. Updated three-phase methodology diagram\n"
    "2. Primary F1 with bootstrap confidence intervals\n"
    "3. Prompt-effect dumbbell plot with Holm significance\n"
    "4. Material-stratified F1 heatmap\n"
    "5. Structured-output reliability and non-empty coverage\n"
    "6. Performance-efficiency trade-off\n",
    encoding="utf-8",
)

zip_path = OUT_DIR.parent / "Paper1_Revised_Mandatory_Figures.zip"
if zip_path.exists():
    zip_path.unlink()
with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
    for path in sorted(OUT_DIR.iterdir()):
        if path.is_file():
            zf.write(path, arcname=path.name)

print("RESULT_DIR:", RESULT_DIR)
print("OUT_DIR:", OUT_DIR)
print("ZIP:", zip_path)
for pth in sorted(OUT_DIR.glob("*.png")):
    print("CREATED:", pth.name)


# Automatically download the package when executed in Google Colab.
try:
    from google.colab import files
    files.download(str(zip_path))
except Exception:
    pass
