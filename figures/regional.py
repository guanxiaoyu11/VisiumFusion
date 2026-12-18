from mapping import *

fig, axs = plt.subplots(2, 3, figsize=(12, 7), layout="constrained")
ax = axs[0, 0]
ax.imshow(image)
ax.set_xlim(data[:, 0].min() - 80, data[:, 0].max() + 80)
ax.set_ylim(data[:, 1].max() + 80, data[:, 1].min() - 80)
regions = np.array_split(xy[:, 1].argsort(), 3)
labels = ["Upper", "Middle", "Lower"]
for ix, col, reg in zip(regions, c, labels):
    ax.scatter(*xy[ix].T, c=col, s=3, label=reg)
ax.legend(
    loc="lower center", bbox_to_anchor=(0.5, -0.18), ncol=3, fontsize=8, frameon=False
)
ax.axis("off")
ax.set_title("A   Spatial bands", loc="left", weight="bold")
mods = ["Current", "Sequence", "Image"]
for k, arr in enumerate([gates, delta]):
    ax = axs[0, k + 1]
    for j, m in enumerate(mods):
        ax.bar(
            np.arange(3) + 0.24 * (j - 1),
            [arr[ix, j].mean() for ix in regions],
            width=0.23,
            color=c[j],
            label=m,
        )
    ax.set_xticks(range(3), labels)
    ax.axhline(0, c="#455568", lw=0.7)
    ax.set_title(
        ["B   Mean gate weight", "C   Mean change in MSE"][k], loc="left", weight="bold"
    )
    if k == 0:
        ax.legend(
            frameon=False,
            fontsize=9,
            ncol=3,
            loc="upper center",
            bbox_to_anchor=(0.5, -0.09),
        )
for j, ax in enumerate(axs[1]):
    ax.scatter(gates[:, j], delta[:, j], s=9, c=c[j], alpha=0.3)
    groups = np.array_split(gates[:, j].argsort(), 10)
    ax.plot(
        [gates[ix, j].mean() for ix in groups],
        [delta[ix, j].mean() for ix in groups],
        "o-",
        c="#172d42",
        ms=4,
    )
    ax.axhline(0, c="#455568", lw=0.7, ls="--")
    ax.set_title(
        "DEF"[j] + "   " + mods[j] + f"   ρ = {summary[j+1][-1]:.3f}",
        loc="left",
        weight="bold",
    )
    ax.set_xlabel("Gate weight")
    if j == 0:
        ax.set_ylabel("MSE after masking − full MSE")
for ax in axs.flat:
    ax.spines[["right", "top"]].set_visible(False)
save(fig, "Fig3")
print("gene PCC", [np.corrcoef(truth[:, j], pred[:, j])[0, 1] for j in range(3)])
