import os
from pathlib import Path
import csv, numpy as np, json, collections

d = np.load("validation.npz" if Path("validation.npz").exists() else "analysis.npz")
f = np.load("null.npz")
obs = f["obs"]
null = f["null"]
r = f["r"]
groups = json.load(open("terms.json"))
genes = d["genes"]
p = (1 + (abs(null) >= abs(obs)).sum(0)) / (len(null) + 1)
order = p.ravel().argsort()
q = np.zeros(p.size)
q[order] = np.minimum.accumulate(
    (p.ravel()[order] * p.size / np.arange(1, p.size + 1))[::-1]
)[::-1].clip(0, 1)
q = q.reshape(p.shape)
reads = collections.defaultdict(set)
for a, b in csv.reader(open("input_genes.csv")):
    reads[a].add(b)
ids = [
    z["id"] for z in csv.DictReader(open("../data/train_lowmem_20261203_162039.csv"))
]


def adj(a, c):
    z = a - c @ np.linalg.lstsq(c, a, rcond=None)[0]
    return z / np.linalg.norm(z, axis=0)


rows = []
mods = ["Mbp + Plp1", "Snap25"]
for m in range(2):
    for j, (go, (term, ix)) in enumerate(groups.items()):
        sign = np.sign(obs[m, j])
        o = np.argsort(-sign * r[m])
        hit = np.isin(o, ix)
        k = np.argmax(np.cumsum(hit / len(ix) - (~hit) / (len(o) - len(ix))))
        lead = genes[o[: k + 1][hit[: k + 1]]]
        keep = np.array([not reads[i].intersection(genes[ix]) for i in ids])
        a = d["X"][:, ix].mean(1)
        values = np.column_stack([a, d["Y"][:, m], d["P"][:, m]])
        row = [
            mods[m],
            go,
            term,
            len(ix),
            obs[m, j],
            p[m, j],
            q[m, j],
            ";".join(lead),
            keep.sum(),
        ]
        for mask in [np.ones(len(ids), bool), keep]:
            v = adj(values[mask], d["C"][mask])
            row.extend(v[:, 0] @ v[:, 1:])
        rows.append(row)
rows.sort(key=lambda t: (t[0], t[6], -abs(t[4])))
for name, content in [
    ("enrichment", rows),
    ("significant", [z for z in rows if z[6] < 0.05]),
]:
    with open(name + ".csv", "w", newline="", encoding="utf-8-sig") as out:
        w = csv.writer(out)
        w.writerow(
            [
                "module",
                "GO",
                "term",
                "size",
                "rank_delta",
                "p",
                "BH_q",
                "core_genes",
                "n_clean",
                "observed",
                "predicted",
                "observed_clean",
                "predicted_clean",
            ]
        )
        w.writerows(content)
with open("gene_ranks.csv", "w", newline="") as out:
    w = csv.writer(out)
    w.writerow(["gene"] + mods)
    w.writerows(zip(genes, *r))
for mod in mods:
    s = [z for z in rows if z[0] == mod and z[6] < 0.05]
    print(mod, len(s), sum(z[4] > 0 for z in s))
    for z in [z for z in rows if z[0] == mod][:8]:
        print(
            z[1],
            z[2],
            z[3],
            *(round(v, 4) for v in z[4:7]),
            *(round(v, 3) for v in z[9:])
        )
