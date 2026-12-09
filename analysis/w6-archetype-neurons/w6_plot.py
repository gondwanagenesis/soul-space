"""Draw the W6 summary figure: persona structure in the 27B's MLP weights.

Panel a is from w6_results.json, panels b-f from w6_results_explore.json;
saves w6_archetypes.png in this folder.
"""

import json

import matplotlib
import matplotlib.patches as mpatches

matplotlib.use("Agg")
import matplotlib.pyplot as plt

BG = "#fbfaf7"
INK = "#1d2433"
MUTED = "#6b7280"
GRID = "#e5e7eb"
MAIN = "#1c66c9"
SECOND = "#c93e2b"

SOURCES = ["pan", "fic", "self", "ph", "occ", "role", "trait", "agent"]
PALETTE = [
    "#1c66c9",
    "#c93e2b",
    "#b7831a",
    "#2f855a",
    "#6b46c1",
    "#0e7490",
    "#9d174d",
    "#4b5563",
]

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "figure.facecolor": BG,
        "axes.facecolor": BG,
        "savefig.facecolor": BG,
        "axes.edgecolor": MUTED,
        "axes.labelcolor": INK,
        "text.color": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.labelcolor": INK,
        "ytick.labelcolor": INK,
        "axes.grid": False,
        "legend.frameon": False,
    }
)


def tidy(ax):
    ax.set_axisbelow(True)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def load(name):
    with open(name, encoding="utf-8") as fh:
        return json.load(fh)


main = load("w6_results.json")
explore = load("w6_results_explore.json")

fig, axes = plt.subplots(2, 3, figsize=(15, 8.5), dpi=150)
ax_a, ax_b, ax_c, ax_d, ax_e, ax_f = axes.ravel()

# (a) eigenvalues by rank -------------------------------------------------
dim = main["dimension"]
rank = list(range(1, len(dim["real_eig"]) + 1))
ax_a.plot(
    rank,
    dim["real_eig"],
    color=MAIN,
    linewidth=1.6,
    marker="o",
    markersize=3.5,
    label="real (persona)",
)
ax_a.plot(
    rank,
    dim["null_eig_p95"],
    color=MUTED,
    linewidth=1.4,
    linestyle="--",
    label="null, template kept (95th pct)",
)
ax_a.plot(
    rank,
    main["dimension_registered_null"]["null_eig_p95"],
    color=SECOND,
    linewidth=1.4,
    linestyle=":",
    label="null as registered (95th pct)",
)
ax_a.set_yscale("log")
ax_a.set_xlabel("eigenvalue rank")
ax_a.set_ylabel("eigenvalue (log)")
ax_a.set_title("Persona structure vs shuffled personas")
ax_a.legend(loc="upper right", fontsize=8)
tidy(ax_a)

# (b) stable ICA components by K -----------------------------------------
ns = explore["ica"]["n_stable"]
ks = sorted(int(k) for k in ns)
vals = [ns[str(k)] for k in ks]
chosen = explore["ica"]["K"]
cols_b = [MAIN if k == chosen else MUTED for k in ks]
ax_b.bar(range(len(ks)), vals, color=cols_b, width=0.7)
ax_b.set_xlim(-0.6, len(ks) - 0.4)
ax_b.set_xticks(range(len(ks)))
ax_b.set_xticklabels([str(k) for k in ks])
ax_b.set_xlabel("K (requested components)")
ax_b.set_ylabel("stable components")
ax_b.set_title("Stable ICA components by K (exploratory)")
tidy(ax_b)

# (c) shares by layer -----------------------------------------------------
layers = list(range(len(explore["layers"]["top64_share"])))
ax_c.plot(
    layers,
    explore["layers"]["top64_share"],
    color=MAIN,
    linewidth=1.8,
    label="top 64 persona components",
)
ax_c.plot(
    layers,
    [s[0] for s in explore["layers"]["top8_share"]],
    color=SECOND,
    linewidth=1.8,
    label="first persona component",
)
ax_c.set_xlabel("layer")
ax_c.set_ylabel("share of neuron variance")
ax_c.set_title("Persona structure by layer")
ax_c.legend(loc="upper right", fontsize=8)
tidy(ax_c)

# (d) concentration ratio per component ----------------------------------
comps = explore["components"]
cnums = [c["component"] for c in comps]
cols = [MAIN if c["archetype_amended"] else MUTED for c in comps]
ax_d.bar(
    range(len(comps)), [c["concentration_ratio"] for c in comps], color=cols, width=0.8
)
ax_d.axhline(1.0, color=INK, linestyle="--", linewidth=1.0)
ax_d.set_xticks(range(0, len(comps), 10))
ax_d.set_xticklabels([str(cnums[i]) for i in range(0, len(comps), 10)])
ax_d.set_xlabel("component")
ax_d.set_ylabel("concentration ratio")
ax_d.set_title("Concentration: real vs shuffled")
tidy(ax_d)

# (e) ICA stability per component ----------------------------------------
ax_e.bar(range(len(comps)), [c["stability"] for c in comps], color=cols, width=0.8)
ax_e.axhline(0.9, color=INK, linestyle="--", linewidth=1.0)
ax_e.set_ylim(0, 1.05)
ax_e.set_xticks(range(0, len(comps), 10))
ax_e.set_xticklabels([str(cnums[i]) for i in range(0, len(comps), 10)])
ax_e.set_xlabel("component")
ax_e.set_ylabel("subsample stability")
ax_e.set_title("ICA stability (80% subsamples)")
tidy(ax_e)

# (f) who is in each candidate's top 200 ---------------------------------
amended = [c for c in comps if c["archetype_amended"]]
if amended:
    left = [0] * len(amended)
    for si, src in enumerate(SOURCES):
        vals_f = [c["tail_sources"].get(src, 0) for c in amended]
        ax_f.barh(
            range(len(amended)),
            vals_f,
            left=left,
            height=0.75,
            color=PALETTE[si],
            label=src,
        )
        left = [a + b for a, b in zip(left, vals_f)]
    ax_f.set_yticks(range(len(amended)))
    ax_f.set_yticklabels(["c%d" % c["component"] for c in amended])
    ax_f.invert_yaxis()
    ax_f.set_xlabel("personas in top 200")
else:
    ax_f.text(
        0.5,
        0.5,
        "no archetype passed",
        ha="center",
        va="center",
        transform=ax_f.transAxes,
        color=MUTED,
        fontsize=12,
    )
    ax_f.set_xticks([])
    ax_f.set_yticks([])
    for side in ("left", "bottom", "top", "right"):
        ax_f.spines[side].set_visible(False)

handles = [mpatches.Rectangle((0, 0), 1, 1, color=PALETTE[i]) for i in range(len(SOURCES))]
ax_f.legend(
    handles,
    SOURCES,
    loc="upper center",
    bbox_to_anchor=(0.5, -0.12),
    ncol=4,
    fontsize=8,
)
ax_f.set_title("Who is in each candidate's top 200 (exploratory)")
if amended:
    tidy(ax_f)

fig.suptitle(
    "W6: persona components through the 27B's MLPs "
    "(layers 0-31, weights only); panels b-f exploratory",
    fontsize=12,
)
fig.tight_layout(rect=(0, 0, 1, 0.96))
fig.savefig("w6_archetypes.png", bbox_inches="tight", facecolor=BG)
