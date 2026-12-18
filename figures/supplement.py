from pathlib import Path
import csv, json, numpy as np, matplotlib.pyplot as plt
from collections import Counter


def read(f):
    return list(csv.DictReader(open(f, encoding="utf-8-sig")))


a = read("bin_data.csv")
b = read("train_lowmem_20261203_162039.csv")
assert [r["id"] for r in a[-1024:]] == [r["id"] for r in b]


def mat(rows, keys):
    return np.array([[float(r[k]) for k in keys.split()] for r in rows])


genes = ["Mbp", "Plp1", "Snap25"]
mods = ["Signal", "Sequence", "Image"]
parts = ["Train", "Validation", "Test"]
Y = mat(a, "Mbp Plp1 Snap25")
y = Y[-1024:]
p = mat(b, "p1 p2 p3")
w = mat(b, "S Q I")
delta = mat(b, "dS dQ dI")
xy = mat(b, "x y")
colors = ["#007975", "#7955ac", "#c4512e"]
plt.rcParams.update(
    {
        "font.size": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
    }
)
figure_number = 0


def page(title, method, result, cap, cols, rows, tab):
    global figure_number
    figure_number += 1
    i = figure_number
    plt.tight_layout()
    plt.savefig(f"FigS{i}.pdf", bbox_inches="tight")
    plt.close()

    def fmt(x):
        return f"{x:.3f}" if isinstance(x, float) else str(x)

    data = [[fmt(x) for x in row] for row in [cols] + rows]
    with open(f"TableS{i}.csv", "w", newline="") as f:
        csv.writer(f).writerows(data)


def panels(labels):
    f, axs = plt.subplots(1, len(labels), figsize=(9, 3.55))
    for j, (ax, l) in enumerate(zip(axs, labels)):
        ax.set_title("ABC"[j] + "   " + l, loc="left", weight="bold", color="#173653")
    return axs


def trio(ax, v):
    for j in range(3):
        ax.plot(v[:, j], "-o", color=colors[j], label=genes[j])
    ax.legend(frameon=False, fontsize=9)


cnt = {r["id"]: int(r["reads"]) for r in read("coverage.csv")}
R = np.array([cnt[z["id"]] for z in b])
assert sum(cnt.values()) == 1967
ax, bx = panels(["Verified read coverage", "Read depth and detection"])
for j in [2, 1]:
    m = R == j
    ax.scatter(
        *xy[m].T, s=7, label=f"{j} read" + ("s" if j > 1 else ""), color=colors[2 - j]
    )
ax.invert_yaxis()
ax.set(xlabel="Image x (pixels)", ylabel="Image y (pixels)")
ax.legend(frameon=False)
for j in [1, 2]:
    bx.bar(
        np.arange(3) + 0.35 * (j - 1),
        100 * (y[R == j] > 0).mean(0),
        0.35,
        color=colors[2 - j],
        label=str(j),
    )
bx.set(xticks=np.arange(3) + 0.175, xticklabels=genes, ylabel="Detected bins (%)")
page(
    "Read pairing and coverage",
    "This supplement accompanies VisiumFusion for spatial gene expression prediction. The archived test set contains 1,024 bins. We matched 1,967 unique parent identifiers to the original current records. Each bin contributed at most two verified non-target reads. Coverage here describes the inputs selected for inference. The spatial matrix supplies the response independently of this cap.",
    "Only 81 bins contributed one read. Coverage groups differ in size and may also differ in tissue composition. Their error contrast is descriptive and cannot establish the effect of increasing read depth.",
    "Selected reads at registered test coordinates and detection frequencies in the corresponding groups. Colours identify the same groups in both panels.",
    ["Reads per bin", "Bins", "Parent reads", "Median UMIs", "Test MSE"],
    [
        [
            j,
            sum(R == j),
            j * sum(R == j),
            np.median(mat(a[-1024:], "UMI")[R == j]),
            np.mean((p[R == j] - y[R == j]) ** 2),
        ]
        for j in [1, 2]
    ],
    "Coverage and prediction error for the archived checkpoint.",
)
ax, bx = panels(["Library size", "Target detection"])
u = mat(a, "UMI").reshape(3, -1)
for j in range(3):
    ax.plot(np.sort(u[j]), np.arange(1, 1025) / 1024, color=colors[j], label=parts[j])
ax.set(xscale="log", xlabel="Total UMIs per bin", ylabel="Cumulative fraction")
ax.legend(frameon=False)
D = (Y.reshape(3, 1024, 3) > 0).sum(1)
for j in range(3):
    bx.bar(np.arange(3) + j * 0.25, D[j] / 10.24, 0.25, color=colors[j])
bx.set(xticks=np.arange(3) + 0.25, xticklabels=genes, ylabel="Detected bins (%)")
page(
    "Expression sparsity across regions",
    "We assessed detection before model fitting by counting positive observations. Library size includes all features in each matrix column. Each region contains 1,024 sampled bins.",
    "Snap25 detection decreased from 293 bins in validation to 188 in test, while median library size increased. A single shift in median sequencing depth therefore provides an incomplete explanation of the regional change.",
    "Empirical cumulative distributions of library size and gene detection by region. The horizontal axis in A uses a logarithmic scale.",
    ["Region", "Median UMIs", *genes, "All three zero"],
    [
        [parts[j], np.median(u[j]), *D[j], sum(Y.reshape(3, 1024, 3)[j].sum(1) == 0)]
        for j in range(3)
    ],
    "Numbers of positive bins and bins with no detected target transcript.",
)
scores = read("scores.csv")
abl = read("ablation.csv")
ax, bx = panels(["Relative reduction vs comparator", "Adding the omitted component"])
s = [scores[j] for j in [10, 11, 12, 8, 7, 6, 3, 2]]
ax.barh(
    [r["Model"] for r in s],
    [float(r["Relative reduction %"]) for r in s],
    color=colors[0],
)
ax.set_xlabel("MSE reduction (%)")
v = [float(r["Test"]) for r in abl[3:7]]
bx.barh(mods + ["Gate"], 100 * (1 - 3.3269 / np.array(v)), color=colors[1])
bx.set_xlabel("MSE reduction (%)")
page(
    "Sensitivity to the choice of comparator",
    r"This section uses the updated aggregate results (full-model MSE 3.3269). We divide each absolute error reduction by the corresponding comparator MSE. Sections S4--S8 and S11 use the archived run (MSE 3.5269), for which bin-level predictions are available.",
    r"The relative gain ranges from 2.84\% against the training mean to 45.78\% against UNI2-h. The small gap to the constant predictor motivates the gene-specific analyses below. Summary scores alone cannot yield paired confidence intervals.",
    "Relative gains over reference predictors and reduced models. In B the denominator is the error after omission.",
    ["Comparator", "MSE", "Absolute decrease", "Decrease (\\%)"],
    [
        [
            r["Model"],
            r["Test"],
            float(r["Test"]) - 3.3269,
            float(r["Relative reduction %"]),
        ]
        for r in s[:6]
    ],
    "Selected reference contrasts on the updated test set.",
)

axs = panels(genes)
e = (p - y) ** 2
for j, ax in enumerate(axs):
    ax.scatter(y[:, j], p[:, j], s=8, alpha=0.26, color=colors[j])
    ax.plot([0, 7], [0, 7], "--", color="#43546a")
    ax.set(xlim=(-0.3, 7.3), ylim=(-0.3, 7.3), xlabel="Observed")
axs[0].set_ylabel("Predicted")
page(
    "Gene-specific prediction errors",
    "We calculated errors separately for each gene in the archived run. The reference prediction is the training mean for that gene. The final column compares the standard deviations of predicted and measured values on the same transformed scale.",
    "Of the three targets, only Snap25 had lower MSE than its gene-specific training mean. The predictions occupy a narrower range than the observations. This compression is particularly evident at high expression. Repeated zeros form a vertical band at the origin of each horizontal axis.",
    "Observed versus predicted expression in the held-out region. The dashed line indicates exact agreement.",
    ["Gene", "MSE", "Mean baseline", "MAE", "Pearson $r$", "SD ratio"],
    [
        [
            g,
            e[:, j].mean(),
            np.mean((y[:, j] - Y[:1024, j].mean()) ** 2),
            np.mean(abs(y[:, j] - p[:, j])),
            np.corrcoef(y[:, j], p[:, j])[0, 1],
            p[:, j].std() / y[:, j].std(),
        ]
        for j, g in enumerate(genes)
    ],
    "Errors and dispersion in 1,024 test bins.",
)
ax, bx = panels(["MSE by detection status", "Share of squared error"])
res = []
for j, g in enumerate(genes):
    m = y[:, j] > 0
    z = e[:, j]
    vals = [z[~m].mean(), z[m].mean()]
    share = z[m].sum() / z.sum()
    for i, val in enumerate(vals):
        ax.bar(
            j + 0.34 * i,
            val,
            0.34,
            color=colors[i],
            label=["Zero", "Positive"][i] if j == 0 else None,
        )
    bx.bar(j, share * 100, color=colors[1])
    bx.bar(j, (1 - share) * 100, bottom=share * 100, color=colors[0])
    res.append([g, sum(m), *vals, 100 * share])
ax.legend(frameon=False)
ax.set(xticks=np.arange(3) + 0.17, xticklabels=genes, ylabel="MSE")
bx.set(xticks=np.arange(3), xticklabels=genes, ylabel="Squared error (%)")
page(
    "Error decomposition by transcript detection",
    "We separated bins with a recorded count of zero from those with a positive count for each target. The error share is the sum of squared residuals in positive bins divided by the total for that gene.",
    "Positive bins accounted for 92.8 percent of the squared error for Plp1 despite comprising only 158 of 1,024 test locations. A zero count can reflect low coverage or low abundance. This stratification identifies where the fitted model incurs error without assigning a biological cause to zero counts.",
    "Conditional mean error and the percentage of total squared error contributed by each detection group.",
    ["Gene", "Positive bins", "Zero MSE", "Positive MSE", "Positive share (\\%)"],
    res,
    "Conditional errors and contributions to total error.",
)
dist = ((xy[:, None] - xy) ** 2).sum(2)
np.fill_diagonal(dist, np.inf)
ks = [4, 8, 12, 16, 24, 32]
vals = []
for k0 in ks:
    adj = dist <= np.partition(dist, k0 - 1, axis=1)[:, k0 - 1, None]
    i, j = np.where(np.triu(adj | adj.T, 1))
    z = np.column_stack([y, p, y - p])
    z -= z.mean(0)
    vals.append((z[i] * z[j]).mean(0) / (z * z).mean(0))
vals = np.array(vals)
for j, ax in enumerate(panels(genes)):
    for h, label in enumerate(["Measured", "Predicted", "Residual"]):
        ax.plot(ks, vals[:, j + 3 * h], "-o", label=label, color=colors[h])
    ax.set(xlabel="Neighbours", ylim=(0, max(vals.flatten()) + 0.06), xticks=ks)
    if j == 0:
        ax.legend(frameon=False, fontsize=9)
        ax.set_ylabel("Moran's I")
page(
    "Sensitivity to spatial neighbourhood size",
    r"We varied $k$ from 4 to 32 within the fixed test partition. Each binary graph includes distance ties and the union of directed neighbour pairs. Residuals equal measured minus predicted expression.",
    "For every tested neighbourhood size, predictions were more spatially autocorrelated than observations for all three genes. The difference for Snap25 persisted at 32 neighbours (0.384 versus 0.054). High autocorrelation can arise when neighbouring predictions vary smoothly even if individual predictions agree poorly with the observations. Section S4 provides the corresponding pointwise agreement.",
    "Global spatial autocorrelation as the graph expands. All graphs use the same bin coordinates.",
    [
        "$k$",
        "Mbp obs.",
        "Mbp pred.",
        "Plp1 obs.",
        "Plp1 pred.",
        "Snap25 obs.",
        "Snap25 pred.",
    ],
    [[k0, *v[[0, 3, 1, 4, 2, 5]]] for k0, v in zip(ks, vals)],
    "Measured and predicted spatial autocorrelation.",
)
axs = panels(mods)
res = []
for j, ax in enumerate(axs):
    z = w[:, j]
    ax.hist(z, bins=np.linspace(0, 1, 21), color=colors[j])
    ax.axvline(np.median(z), color="black", ls="--")
    ax.set_xlabel("Gate weight")
    res.append([mods[j], *np.quantile(z, [0.1, 0.5, 0.9]), sum(w.argmax(1) == j)])
axs[0].set_ylabel("Bins")
page(
    "Variation in modality weights",
    "For each bin we recorded the three softmax outputs before multiplication by the modality vectors. We counted the highest-weight modality separately for each bin. The weights sum to one within each bin.",
    "The current branch received the highest weight in 916 of 1,024 bins, whereas sequence ranked first in only one bin. A high gate weight can accompany a small feature norm. The relative scale of feature vectors and the nonlinear regression head both affect the prediction. Section S8 therefore examines changes in loss after each branch is masked.",
    "Empirical distributions of softmax weights. Dashed lines show medians. The three panels use independent count scales.",
    ["Modality", "10th percentile", "Median", "90th percentile", "Highest weight"],
    res,
    "Weight quantiles and numbers of bins with the largest weight.",
)
axs = panels(mods)
res = []
for j, ax in enumerate(axs):
    z = delta[:, j]
    ax.plot(np.sort(z), np.arange(1, 1025) / 1024, c=colors[j], lw=2)
    ax.axvline(0, ls="--", c="grey")
    ax.set_xlabel("Change in MSE")
    res.append([mods[j], z.mean(), *np.quantile(z, [0.1, 0.5, 0.9]), sum(z > 0)])
axs[0].set_ylabel("Cumulative fraction")
page(
    "Heterogeneity of masking effects",
    "We set one gate to zero at inference and renormalized the two remaining gates. A positive change means that masking increased the average squared error across the three genes. The original learned parameters were held fixed.",
    "Masking histology increased error in 542 bins. Its median effect was positive (0.041), whereas the mean was negative ($-0.042$). The sign of the mean can depend on a small number of large changes. These within-checkpoint comparisons address a different question from the model comparisons in S3.",
    "Cumulative distributions of paired changes in bin-level MSE. The dashed line marks zero.",
    ["Modality", "Mean", "10th", "Median", "90th", "Bins harmed"],
    res,
    "The last column counts bins with a positive change in MSE.",
)
go = read("enrichment.csv")
sig = [r for r in go if float(r["BH_q"]) < 0.05]
labels = ["Mbp + Plp1", "Snap25"]
res = []
for j, ax in enumerate(panels(labels)):
    s = [r for r in go if r["module"] == labels[j]]
    v = mat(s, "rank_delta BH_q size")
    x, q, n = v.T
    ax.scatter(
        x,
        -np.log10(q),
        s=6 + 0.32 * n,
        c=np.where(q >= 0.05, "#bfc8d0", np.where(x > 0, colors[2], colors[0])),
        alpha=0.7,
    )
    ax.axhline(-np.log10(0.05), ls="--", c="grey")
    ax.set(xlabel="Mean rank difference", ylabel="−log10 adjusted P")
    res.append(
        [
            labels[j],
            len(s),
            sum((q < 0.05) & (x > 0)),
            sum((q < 0.05) & (x < 0)),
            sum(q >= 0.05),
        ]
    )
page(
    "Full distribution of GO enrichment tests",
    "The discovery analysis covered 292,451 bins. Of 317 eligible non-target features, 290 had unambiguous symbols and informative annotations. We tested 394 Biological Process terms for each score. We adjusted all 788 spatial permutation probabilities together.",
    "The 73 significant score--term pairs represent 69 distinct terms. Four terms passed the threshold for both scores. Shared gene membership can also link terms with different identifiers. Only seven eligible genes mapped to myelination, below the minimum of 15.",
    "Each point denotes one term. Size reflects gene-set size. Red and teal indicate positive and negative rank differences below the 5\\% false discovery threshold.",
    ["Score", "Tests", "Positive", "Negative", "Above threshold"],
    res,
    "Direction of enrichment among all tested terms.",
)
axs = panels(labels)
res = []
for j, ax in enumerate(axs):
    s = [r for r in sig if r["module"] == labels[j]]
    v = mat(s, "observed predicted observed_clean predicted_clean n_clean")
    for h in range(2):
        z = v[:, h]
        c = v[:, h + 2]
        ax.scatter(
            z, c, s=34, alpha=0.72, c=colors[h], label=["Measured", "Predicted"][h]
        )
        res.append(
            [
                labels[j],
                ["Measured", "Predicted"][h],
                len(z),
                int(min(v[:, 4])),
                np.median(abs(z - c)),
                max(abs(z - c)),
            ]
        )
    ax.plot([-0.17, 0.2], [-0.17, 0.2], "--", c="gray")
    ax.set(
        xlabel="All test bins",
        ylabel="After overlap exclusion",
        xlim=(-0.17, 0.2),
        ylim=(-0.17, 0.2),
    )
    ax.legend(frameon=False, fontsize=9)
page(
    "Sensitivity to shared input genes",
    "For each discovery-significant term we removed test bins where a selected read mapped to any member gene. We recomputed partial correlations between gene-set expression and measured or predicted scores, adjusting for library size and detected features in the retained subset.",
    "For the 60 Snap25 associations, the median absolute change was 0.005 for measured scores and 0.007 for predictions. The retained locations vary by term. Changes in correlation therefore incorporate changes in sample composition. This check addresses direct overlap with selected input genes. Shared cell populations and indirect co-expression can still influence the associations.",
    "Each point represents one discovery-significant score--term pair. The identity line indicates unchanged correlation after exclusion.",
    ["Score", "Source", "Terms", "Min. bins", "Median change", "Max. change"],
    res,
    "Absolute changes in partial correlation. The full term list is provided in enrichment.csv.",
)

rng = np.random.default_rng(42)
diff = e - (y - Y[:1024].mean(0)) ** 2
diff = np.column_stack((diff, diff.mean(1)))
res = []
axs = panels(["64-pixel blocks", "96-pixel blocks", "128-pixel blocks"])
for h, width in enumerate([64, 96, 128]):
    _, inv = np.unique(xy.astype(int) // width, axis=0, return_inverse=True)
    inv = inv.ravel()
    counts = np.bincount(inv)
    K = len(counts)
    sums = np.column_stack([np.bincount(inv, weights=z) for z in diff.T])
    ix = rng.integers(0, K, (5000, K))
    vals = sums[ix].sum(1) / counts[ix].sum(1)[:, None]
    lo, hi = np.quantile(vals, [0.025, 0.975], axis=0)
    ax = axs[h]
    ax.axvline(0, ls="--", color="gray")
    for j, g in enumerate(genes + ["Overall"]):
        mid = diff[:, j].mean()
        ax.plot([lo[j], hi[j]], [j, j], lw=2, c=colors[h])
        ax.scatter(mid, j, color=colors[h])
        if j == 3:
            res.append([width, K, mid, lo[j], hi[j]])
    ax.set(
        yticks=range(4),
        yticklabels=genes + ["Overall"],
        xlabel="Paired MSE difference",
        xlim=(-0.65, 1.35),
    )
    ax.invert_yaxis()
page(
    "Spatial block resampling",
    "We subtracted the training-mean squared error from the archived model squared error in each bin and gene. We partitioned high-resolution image coordinates into square blocks anchored at the image origin. For each width we resampled occupied blocks with replacement 5,000 times using seed 42. Each draw retained all bins in the sampled blocks and used the total number of sampled bins as the denominator.",
    "At all three widths, the overall interval included zero. These intervals describe sensitivity to the sampled locations in one section. They condition on the fitted parameters and do not quantify between-animal variation or uncertainty in the updated aggregate scores.",
    "Points show paired estimates. Lines span the 2.5th to 97.5th bootstrap percentiles. Values below zero favour the archived model.",
    ["Width (px)", "Blocks", "Difference", "Lower", "Upper"],
    res,
    "Mean difference across three genes and percentile intervals.",
)
items = ["0099536", "0007268", "0017157", "0016192", "0006412", "0009058"]
short = [
    "Synaptic signalling",
    "Chemical transmission",
    "Exocytosis regulation",
    "Vesicle transport",
    "Translation",
    "Biosynthesis",
]
sets = [
    set(
        next(r for r in sig if r["module"] == "Snap25" and r["GO"] == "GO:" + go)[
            "core_genes"
        ].split(";")
    )
    for go in items
]
jac = np.array([[len(x & z) / len(x | z) for z in sets] for x in sets])
fig, ax = plt.subplots(figsize=(8.8, 3.8))
ax.imshow(jac, vmin=0, vmax=1, cmap="GnBu", aspect="auto")
for (i, j), v in np.ndenumerate(jac):
    ax.text(
        j,
        i,
        f"{v:.2f}",
        ha="center",
        va="center",
        color="white" if v > 0.59 else "#162c40",
    )
ax.set(
    xticks=range(6),
    xticklabels=list("ABCDEF"),
    yticks=range(6),
    yticklabels=[k + "   " + v for k, v in zip("ABCDEF", short)],
)
ax.xaxis.tick_top()
res = [
    [l, "GO:" + g, len(z), len(z & sets[0]), jac[i, 0]]
    for i, (l, g, z) in enumerate(zip("ABCDEF", items, sets))
]
page(
    "Shared core genes in the Snap25 analysis",
    "For six terms selected from the main GO analysis, we used the core genes defined by the maximal separation of member and nonmember ranks. For two core sets, the Jaccard index equals the size of the intersection divided by the size of the union. The same letter codes identify rows and columns.",
    "All 18 core genes for chemical synaptic transmission also occurred among the 23 synaptic signalling core genes. Synaptic signalling and exocytosis regulation share Syt1, Cplx1, Stxbp1, Vamp2 and Rab3a among their core genes. Shared members help explain why related terms appear together. Counting each term as independent evidence would exaggerate the breadth of the result.",
    "Pairwise Jaccard indices for the six core sets. A value of one denotes identical membership.",
    ["Code", "GO identifier", "Core genes", "Shared with A", "Jaccard with A"],
    res,
    "Overlap with the synaptic signalling core set.",
)
