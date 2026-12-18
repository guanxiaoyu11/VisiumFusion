import os
import numpy as np, csv, gzip, re, functools, collections
from pathlib import Path

D = np.load("matrix.npz")
names = D["names"]
freq = D["freq"]
targets = ["Mbp", "Plp1", "Snap25"]
candidate = set(names[freq >= 0.05]) - set(targets)
terms = {}
parents = {}
alt = {}
for chunk in open("go.obo", encoding="utf8").read().split("[Term]")[1:]:
    if "namespace: biological_process" not in chunk or "is_obsolete: true" in chunk:
        continue
    go = re.search(r"id: (GO:\d+)", chunk)[1]
    terms[go] = re.search(r"\nname: (.+)", chunk)[1]
    parents[go] = re.findall(r"\n(?:is_a: |relationship: part_of )(GO:\d+)", chunk)
    for v in re.findall(r"alt_id: (GO:\d+)", chunk):
        alt[v] = go


@functools.lru_cache(None)
def ancestors(go):
    return {go}.union(*(ancestors(p) for p in parents.get(go, [])))


ann = collections.defaultdict(set)
for line in gzip.open("mgi.gaf.gz", "rt", encoding="utf8"):
    if line.startswith("!"):
        continue
    r = line.split("\t")
    g = r[2]
    go = alt.get(r[4], r[4])
    if (
        g in candidate
        and r[8] == "P"
        and "NOT" not in r[3]
        and go in terms
        and go != "GO:0008150"
    ):
        ann[g].update(ancestors(go))
print([g for g in ann if sum(names == g) > 1])
genes = sorted(g for g in ann if sum(names == g) == 1)
G = len(genes)
groups = collections.defaultdict(list)
for j, g in enumerate(genes):
    for go in ann[g]:
        groups[go].append(j)
groups = {
    k: groups[k] for k in sorted(groups) if 15 <= len(groups[k]) <= min(500, G - 1)
}
print("candidate mapped sets", len(candidate), G, len(groups), flush=True)
idx = D["idx"]
N = len(idx) - 1024
loc = np.full(len(names), -1)
assert all(sum(names == g) == 1 for g in genes + targets)
for j, g in enumerate(genes + targets):
    loc[np.where(names == g)[0]] = j
mapping = np.full(int(max(D["cols"].max(), idx.max())) + 1, -1, dtype=np.int32)
mapping[idx] = np.arange(len(idx))
X = np.zeros((len(idx), G + 3), np.float32)
rr = D["rows"]
cc = D["cols"]
v = D["counts"]
for lo in range(0, len(v), 1000000):
    sl = slice(lo, lo + 1000000)
    x = mapping[cc[sl]]
    y = loc[rr[sl]]
    ok = (x >= 0) & (y >= 0)
    X[x[ok], y[ok]] = v[sl][ok]
X = np.log1p(X * (10000 / D["total"][:, None])).astype("f")
test = list(csv.DictReader(open("../data/train_lowmem_20261203_162039.csv")))
assert np.allclose(X[N:, -3:], [[float(r[g]) for g in targets] for r in test])
pred = np.array([[float(r[g]) for g in ("p1", "p2", "p3")] for r in test])
mu = X[:N].mean(0, dtype=float)
sd = X[:N].std(0, dtype=float)


def module(x):
    return np.column_stack((x[:, :2].mean(1), x[:, 2]))


pred = module((pred - mu[-3:]) / sd[-3:])
X -= mu
X /= sd
Y = module(X[:, -3:])
X = X[:, :G].copy()
C = np.column_stack((np.ones(len(idx)), np.log1p(D["total"]), D["det"]))


def adjust(x, c):
    q = np.linalg.qr(c)[0].astype("f")
    z = x - q @ (q.T @ x)
    return z / np.linalg.norm(z, axis=0)


A = adjust(X[:N], C[:N])
B = adjust(Y[:N], C[:N])
np.savez(
    "analysis.npz",
    A=A,
    B=B,
    X=X[N:],
    Y=Y[N:],
    P=pred,
    C=C[N:],
    genes=genes,
    xy=D["xy"][:N],
)
import json

json.dump({go: [terms[go], groups[go]] for go in groups}, open("terms.json", "w"))
print("finished", flush=True)
