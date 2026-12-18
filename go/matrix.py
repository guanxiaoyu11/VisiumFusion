import os
import h5py, numpy as np, duckdb, glob, csv
from pathlib import Path

root = Path(os.environ["VISIUM_ROOT"])
db = duckdb.connect(str(Path(os.environ["VISIUM_DB"])), read_only=True)
cuts = np.quantile(db.sql("select x from samples").fetchnumpy()["x"], [0.6, 0.8])
print("cuts", cuts)
pos = {r[0]: r[1:] for r in db.sql("select bin_id,x,y from labels").fetchall()}
f = h5py.File(root / "filtered_feature_bc_matrix.h5")["matrix"]
names = f["features/name"][:].astype(str)
ids = f["barcodes"][:].astype(str)
xy = np.array([pos.get(b, (-1, -1)) for b in ids])
p = f["indptr"][:]
a = f["indices"][:]
v = f["data"][:]
n = np.diff(p)
train = (xy[:, 0] >= 0) & (xy[:, 0] <= cuts[0] - 16) & (n > 0)
test = list(csv.DictReader(open("../data/train_lowmem_20261203_162039.csv")))
look = {b: i for i, b in enumerate(ids)}
idx = np.r_[np.where(train)[0], [look[r["id"]] for r in test]]
assert len(set(idx)) == len(idx)
freq = np.bincount(a[np.repeat(train, n)], minlength=len(names)) / sum(train)
print(
    "training",
    sum(train),
    [(t, sum(freq >= t)) for t in [0.05, 0.02, 0.01, 0.005, 0.001]],
)
keep = np.where((freq >= 0.001) | np.isin(names, ["Mbp", "Plp1", "Snap25"]))[0]
print(len(keep))
total = np.add.reduceat(v, p[:-1]) if min(n) > 0 else np.diff(np.r_[0, v.cumsum()][p])
j = np.repeat(np.arange(len(n), dtype=np.int32), n)
mask = np.isin(a, keep)
np.savez(
    "matrix.npz",
    rows=a[mask],
    cols=j[mask],
    counts=v[mask],
    idx=idx,
    xy=xy[idx],
    names=names,
    freq=freq,
    total=total[idx],
    det=n[idx],
)
