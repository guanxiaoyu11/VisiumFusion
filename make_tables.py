import csv
from pathlib import Path

root = Path(__file__).parent
for f in ("scores", "ablation", "moran_all", "regions"):
    (root / "tables" / f"{f}.csv").write_bytes(
        (root / "build" / f"{f}.csv").read_bytes()
    )
cols = [
    "module",
    "GO",
    "term",
    "size",
    "rank_delta",
    "p",
    "BH_q",
    "n_clean",
    "observed",
    "predicted",
    "observed_clean",
    "predicted_clean",
]
with open(root / "data/enrichment.csv", encoding="utf-8-sig") as f:
    rows = list(csv.DictReader(f))
terms = [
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
for i in (4, 5):
    with open(root / "tables" / f"Fig{i}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for j, t in enumerate(terms):
            for r in rows:
                if r["GO"] == "GO:" + t and (
                    i == 4 or (r["module"] == "Snap25") == (j >= 6)
                ):
                    w.writerow(r)
with open(root / "data/train_lowmem_20261203_162039.csv") as f:
    rows = list(csv.DictReader(f))
for name, keys in [
    ("FigS13", "id x y Mbp Plp1 Snap25 p1 p2 p3"),
    ("FigS14", "id x y S Q I dS dQ dI"),
]:
    with open(root / "tables" / f"{name}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys.split(), extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
