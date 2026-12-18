from comparison import *


def rank(a):
    _, i, n = np.unique(a, return_inverse=True, return_counts=True)
    return (np.cumsum(n) - (n - 1) / 2)[i]


def spearmanr(a, b):
    return [np.corrcoef(rank(a), rank(b))[0, 1]]


from PIL import Image

p = d / "train_lowmem_20261203_162039.csv"
x = np.loadtxt(p, delimiter=",", skiprows=1, usecols=range(1, 12))
assert np.allclose(x[:, :5], data[-1024:])
xy = x[:, :2]
truth = x[:, 2:5]
pred = x[:, 5:8]
gates = x[:, 8:11]
delta = np.loadtxt(p, delimiter=",", skiprows=1, usecols=(12, 13, 14))
assert np.allclose(gates.sum(1), 1)
print("MSE", np.mean((truth - pred) ** 2))
image = Image.open(d / "tissue_hires_image.png")


def maps(arrays, titles, n):
    fig, axs = plt.subplots(
        len(arrays),
        3,
        figsize=(10, 5 * len(arrays)),
        layout="constrained",
        squeeze=False,
    )
    for i, (a, title) in enumerate(zip(arrays, titles)):
        lo, hi = 0, max(truth.max(), pred.max())
        cm = "viridis"
        if n == "FigS14":
            lo, hi = 0, 1
        if title in ("Residual", "Mask effect"):
            hi = np.quantile(abs(a), 0.98)
            lo = -hi
            cm = "RdBu_r"
        for j, ax in enumerate(axs[i]):
            ax.imshow(image, alpha=0.46)
            sc = ax.scatter(*xy.T, c=a[:, j], s=9, cmap=cm, vmin=lo, vmax=hi)
            ax.set(
                xlim=(xy[:, 0].min() - 40, xy[:, 0].max() + 40),
                ylim=(xy[:, 1].max() + 40, xy[:, 1].min() - 40),
            )
            ax.set_title(
                title
                + " / "
                + (genes if n == "FigS13" else ["Current", "Sequence", "Image"])[j]
            )
            ax.axis("off")
        fig.colorbar(sc, ax=axs[i].tolist(), shrink=0.65)
    save(fig, n)


maps([truth, pred, truth - pred], ["Observed", "Predicted", "Residual"], "FigS13")
maps([gates, delta], ["Gate", "Mask effect"], "FigS14")
for title, Z in [("Predicted", pred), ("Residual", truth - pred)]:
    for j, g in enumerate(genes):
        rows.append(["Test", title, g, *moran(Z[:, j], edge), len(edge[0])])
table("moran_all", rows)
summary = [["region", "modality", "n", "mean gate", "mean delta", "Spearman"]]
for reg, ix in [("All", np.arange(len(x)))] + list(
    zip(["Upper", "Middle", "Lower"], np.array_split(xy[:, 1].argsort(), 3))
):
    for j, m in enumerate(["Signal", "Sequence", "Image"]):
        summary.append(
            [
                reg,
                m,
                len(ix),
                gates[ix, j].mean(),
                delta[ix, j].mean(),
                spearmanr(gates[ix, j], delta[ix, j])[0],
            ]
        )
table("regions", summary)
print(summary)
