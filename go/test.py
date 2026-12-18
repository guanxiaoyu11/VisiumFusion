import os
import numpy as np, json, csv

d = np.load("analysis.npz")
A = d["A"]
B = d["B"]
xy = d["xy"]
G = A.shape[1]
names = d["genes"]
groups = json.load(open("terms.json"))
M = np.zeros((G, len(groups)))
for j, (name, ix) in enumerate(groups.values()):
    M[ix, j] = 1
size = M.sum(0)
M = M / size - (1 - M) / (G - size)
rng = np.random.default_rng(42)
n = len(A)
ind = rng.permutation(n)
use = ind[:292400]
blocks = []
for band in np.array_split(use[np.argsort(xy[use, 0])], 17):
    for b in np.split(band[np.argsort(xy[band, 1])], 43):
        blocks.append(b[np.lexsort((xy[b, 0], xy[b, 1] // 4))])
blocks = np.array(blocks)


def score(r):
    return r.argsort(axis=1).argsort(axis=1) @ M


r = B.T @ A
obs = score(r)
out = []
P = 4999
for start in range(0, P, 100):
    num = min(100, P - start)
    u = np.stack(
        [
            np.r_[blocks[rng.permutation(len(blocks))].ravel(), ind[292400:]]
            for _ in range(num)
        ]
    )
    if start == 0:
        T = A[np.r_[blocks.ravel(), ind[292400:]]]
    z = B[u].transpose(0, 2, 1).reshape(2 * num, n)
    out.append(score(z @ T).reshape(num, 2, -1))
    if start % 1000 == 0:
        print(start, flush=True)
null = np.concatenate(out)
np.savez("null.npz", null=null, obs=obs, r=r)
