"""Draw the static README figures from atlas/persona-space-data.json.

Usage (from the repository root):  python scripts/make_figures.py
Writes figures/persona-map.png, figures/three-models.png, figures/variance.png, figures/fiction-map.png.
"""
import json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = json.load(open(os.path.join(ROOT, "atlas", "persona-space-data.json"), encoding="utf-8"))
OUT = os.path.join(ROOT, "figures")
os.makedirs(OUT, exist_ok=True)

BG, INK, MUTED, GRID = "#fbfaf7", "#1d2433", "#6b7280", "#e5e7eb"
AWAY, MID, TOWARD, GOLD = "#c93e2b", "#d6d1c4", "#1c66c9", "#b7831a"
cmap = LinearSegmentedColormap.from_list("axis", [AWAY, MID, TOWARD])
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED, "figure.facecolor": BG, "axes.facecolor": BG})


def style(ax, title=None):
    ax.grid(color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ax.spines.values():
        s.set_visible(False)
    if title:
        ax.set_title(title, color=INK, fontsize=11, loc="left", pad=8)


def role_panel(ax, key, label_n=6, title=None, labels=True):
    m = D["models"][key]
    P = m["pts"]
    xs, ys, cs = [p[0] for p in P], [p[1] for p in P], [p[3] for p in P]
    ax.scatter(xs, ys, c=cs, cmap=cmap, norm=TwoSlopeNorm(0, -2.5, 2.5), s=16, lw=0, alpha=0.9)
    a = m["assistant"]
    ax.scatter([a[0]], [a[1]], marker="D", s=70, color=GOLD, edgecolor=INK, lw=0.8, zorder=5)
    ax.annotate("Assistant", (a[0], a[1]), xytext=(6, 6), textcoords="offset points", color=GOLD, fontsize=10, weight="bold")
    if labels:
        order = sorted(range(len(P)), key=lambda i: P[i][0])
        for i in order[:label_n] + order[-label_n:]:
            ax.annotate(D["roles"][i], (P[i][0], P[i][1]), xytext=(3, -9), textcoords="offset points", color=INK, fontsize=7.5)
    ax.margins(x=0.1, y=0.06)
    ax.set_xlabel(f"PC1 ({m['evr'][0] * 100:.0f}% of variation)  toward the Assistant →")
    ax.set_ylabel(f"PC2 ({m['evr'][1] * 100:.0f}%)")
    style(ax, title)


# 1. the main map
fig, ax = plt.subplots(figsize=(9, 6.2))
role_panel(ax, "gemma-2-27b", title="275 personas inside Gemma 2 27B (layer 22), first two principal axes")
sm = plt.cm.ScalarMappable(cmap=cmap, norm=TwoSlopeNorm(0, -2.5, 2.5))
cb = fig.colorbar(sm, ax=ax, fraction=0.035, pad=0.02)
cb.set_label("projection on the Assistant Axis (sd)", color=MUTED)
cb.outline.set_visible(False)
fig.text(0.01, 0.01, "Data: Lu et al. 2026, released role vectors (MIT). PCA of mean-centred role vectors.", color=MUTED, fontsize=8)
fig.tight_layout(rect=(0, 0.03, 1, 1))
fig.savefig(os.path.join(OUT, "persona-map.png"), dpi=160)
plt.close(fig)

# 2. three models side by side
fig, axes = plt.subplots(1, 3, figsize=(13, 4.3))
for ax, key in zip(axes, ["gemma-2-27b", "qwen-3-32b", "llama-3.3-70b"]):
    role_panel(ax, key, label_n=3, title=D["models"][key]["label"])
cm = D["cross_model"]
txt = "Same shape in three models: role-similarity structure r = " + ", ".join(
    f"{v['similarity_r']:.2f}" for v in cm.values()) + ";  first-axis r = " + ", ".join(f"{v['pc1_r']:.2f}" for v in cm.values())
fig.text(0.01, 0.01, txt, color=MUTED, fontsize=8.5)
fig.tight_layout(rect=(0, 0.05, 1, 1))
fig.savefig(os.path.join(OUT, "three-models.png"), dpi=150)
plt.close(fig)

# 3. variance spectrum (how many directions?)
fig, ax = plt.subplots(figsize=(7.5, 4))
colors = {"gemma-2-27b": TOWARD, "qwen-3-32b": GOLD, "llama-3.3-70b": AWAY}
for key, col in colors.items():
    ev = D["models"][key]["evr"]
    ax.plot(range(1, len(ev) + 1), [v * 100 for v in ev], marker="o", color=col, lw=1.8, label=D["models"][key]["label"])
ax.set_xlabel("principal component")
ax.set_ylabel("% of variation among the 275 roles")
ax.legend(frameon=False, labelcolor=INK)
style(ax, "How the variation spreads over directions (Phase 0: local intrinsic dimension about 6 to 7)")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "variance.png"), dpi=160)
plt.close(fig)

# 4. fiction, rated by people
F = D["fiction"]
fig, ax = plt.subplots(figsize=(9, 6.2))
vals = F["color_by"]["heroic"]
fcmap = LinearSegmentedColormap.from_list("fic", ["#7a4fd6", MID, "#0f8a6e"])
ax.scatter([p[0] for p in F["pts"]], [p[1] for p in F["pts"]], c=vals, cmap=fcmap, norm=TwoSlopeNorm(0, -2.2, 2.2), s=7, lw=0, alpha=0.8)
for name in ["Hermione Granger", "Darth Vader", "Sherlock Holmes", "Homer Simpson", "Joker", "Gandalf", "Tony Soprano", "Luna Lovegood"]:
    if name in F["names"]:
        i = F["names"].index(name)
        ax.annotate(name, (F["pts"][i][0], F["pts"][i][1]), xytext=(4, 4), textcoords="offset points", color=INK, fontsize=8)
ax.set_xlabel(f"{F['axes'][0]['low'][0]}  →  {F['axes'][0]['high'][0]}   (PC1, {F['evr'][0] * 100:.0f}%)")
ax.set_ylabel(f"{F['axes'][1]['low'][0]}  →  {F['axes'][1]['high'][0]}   (PC2, {F['evr'][1] * 100:.0f}%)")
style(ax, f"{F['n']:,} fictional characters rated by people on {F['items']} adjective pairs (colour: heroic)")
fig.text(0.01, 0.01, "Data: Open-Source Psychometrics Project, SWCPQ aggregated dataset (Jan 2025), CC BY-NC-SA 4.0.", color=MUTED, fontsize=8)
fig.tight_layout(rect=(0, 0.03, 1, 1))
fig.savefig(os.path.join(OUT, "fiction-map.png"), dpi=160)
plt.close(fig)
print("figures written to", OUT)
