import numpy as np, csv, matplotlib.pyplot as plt, textwrap
from matplotlib.colors import TwoSlopeNorm

r = list(csv.DictReader(open("enrichment.csv", encoding="utf-8-sig")))
plt.rcParams.update(
    {
        "font.size": 10,
        "pdf.fonttype": 42,
        "axes.spines.right": False,
        "axes.spines.top": False,
    }
)
sel = [
    "0006811",
    "0055085",
    "0030001",
    "0042254",
    "0022613",
    "0009059",
    "0099536",
    "0007268",
    "0017157",
    "0016192",
    "0006412",
    "0009058",
]
mods = ["Mbp + Plp1", "Snap25"]
fig, ax = plt.subplots(1, 2, figsize=(11.6, 6.3), layout="constrained", sharey=True)
for j, m in enumerate(mods):
    s = [next(v for v in r if v["module"] == m and v["GO"] == "GO:" + go) for go in sel]
    y = np.arange(len(s))[::-1]
    x = np.array([float(v["rank_delta"]) for v in s])
    q = np.array([float(v["BH_q"]) for v in s])
    print(m, [(v["term"], round(float(v["BH_q"]), 3)) for v in s])
    a = ax[j]
    a.axvline(0, color="#738498", lw=0.8)
    a.axhline(5.5, color="#b7bfc7", ls="--", lw=0.8)
    for i, v in enumerate(s):
        col = ("#bd4c31" if x[i] > 0 else "#197493") if q[i] < 0.05 else "#cbd0d8"
        a.hlines(y[i], 0, x[i], color=col, lw=2)
        a.scatter(x[i], y[i], s=23 + float(v["size"]) * 0.9, c=col)
    a.set(
        yticks=y,
        yticklabels=[v["term"].capitalize() for v in s],
        xlim=(-125, 125),
        xlabel="Mean rank difference",
    )
    a.set_title("AB"[j] + "   " + m, loc="left", weight="bold")
    a.spines["left"].set_visible(False)
    a.tick_params(axis="y", length=0)
fig.supxlabel(
    "Blue: lower ranks     Red: higher ranks     Grey: FDR ≥ 0.05     Dot size: gene count",
    fontsize=10,
)


def save(fig, n):
    for ext in ["pdf", "png"]:
        fig.savefig(n + "." + ext, dpi=300, bbox_inches="tight")
    fig.savefig(n + "_preview.png", dpi=70, bbox_inches="tight")


save(fig, "Fig4")
s = [
    next(v for v in r if v["module"] == mods[j // 6] and v["GO"] == "GO:" + go)
    for j, go in enumerate(sel)
]
vals = np.array(
    [
        [
            float(v[k])
            for k in ["observed", "predicted", "observed_clean", "predicted_clean"]
        ]
        for v in s
    ]
)
fig, a = plt.subplots(figsize=(9.6, 6.6), layout="constrained")
im = a.imshow(vals, aspect="auto", vmin=-0.18, vmax=0.18, cmap="RdBu_r")
for (i, j), v in np.ndenumerate(vals):
    a.text(
        j,
        i,
        f"{v:.3f}",
        ha="center",
        va="center",
        color="white" if abs(v) > 0.105 else "#172c45",
    )
a.set_yticks(range(12), [v["term"].capitalize() for v in s])
a.set_xticks(range(4), ["Measured", "Predicted", "Measured", "Predicted"])
a.xaxis.tick_top()
a.axhline(5.5, color="black")
a.axvline(1.5, color="white", lw=3)
for j, l in enumerate(["All test bins", "No shared input genes"]):
    a.text(0.25 + 0.5 * j, 1.08, l, transform=a.transAxes, ha="center", weight="bold")
a.set_xlabel("Rows 1–6: Mbp + Plp1     /     Rows 7–12: Snap25", labelpad=10)
fig.colorbar(im, ax=a, label="Partial Pearson correlation", shrink=0.8)
save(fig, "Fig5")
