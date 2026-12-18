import numpy as np, matplotlib.pyplot as plt, csv, sys
from pathlib import Path

d = Path.cwd()


def load(name):
    with open(name, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


models = load("scores.csv")
variants = load("ablation.csv")
names = [r["Model"] for r in models]
scores = np.array([float(r["Test"]) for r in models])
abl = [r["Variant"] for r in variants]
loss = np.array([float(r["Test"]) for r in variants])
c = ["#00796b", "#6653aa", "#c55a35"]


def save(f, n):
    for ext in ("pdf", "png"):
        f.savefig(d / (n + "." + ext), dpi=250, bbox_inches="tight")
    plt.close(f)


def table(name, rows):
    with (d / (name + ".csv")).open("w", newline="") as f:
        csv.writer(f).writerows(rows)


fig, axs = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
for ax, l, v, co, title in zip(
    axs,
    [names, abl],
    [scores, loss - loss[-1]],
    [
        3 * [c[0]]
        + [c[1]]
        + 3 * [c[2]]
        + 2 * ["#568ab5"]
        + ["#142f48"]
        + 3 * ["#85949f"],
        c + c + ["#568ab5", "#142f48"],
    ],
    ["A   Test MSE", "B   Increase in MSE relative to full model"],
):
    ax.barh(l, v, color=co, height=0.65)
    ax.invert_yaxis()
    ax.set_xlim(0, max(v) * 1.23)
    ax.spines[:].set_visible(False)
    for j, x in enumerate(v):
        ax.text(x + 0.05, j, f"{x:.4f}", va="center")
    ax.set_title(title, loc="left", weight="bold")
save(fig, "Fig2")
data = np.loadtxt(d / "bin_data.csv", delimiter=",", skiprows=1, usecols=range(1, 6))


def graph(x):
    dist = ((x[:, None] - x) ** 2).sum(2)
    np.fill_diagonal(dist, np.inf)
    adj = dist <= np.partition(dist, 7, axis=1)[:, 7, None]
    return np.where(np.triu(adj | adj.T, 1))


def moran(x, edge):
    a, b = edge
    z = x - x.mean()
    v = (z * z).mean()

    def stat(t):
        return (t[a] * t[b]).mean() / v

    obs = stat(z)
    rng = np.random.default_rng(42)
    perm = np.array([stat(rng.permutation(z)) for _ in range(999)])
    e = -1 / (len(x) - 1)
    return obs, (1 + sum(abs(perm - e) >= abs(obs - e))) / 1000


genes = ["Mbp", "Plp1", "Snap25"]
rows = [["Region", "Outcome", "Gene", "I", "P", "Edges"]]
for name, z in zip(["Train", "Validation", "Test"], np.split(data, 3)):
    edge = graph(z[:, :2])
    for j, g in enumerate(genes):
        rows.append([name, "Observed", g, *moran(z[:, j + 2], edge), len(edge[0])])
table("observed", rows)
print(rows)
