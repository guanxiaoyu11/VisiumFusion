from pathlib import Path
import sys, json, argparse, csv

out = Path(__file__).resolve().parent
out = Path.cwd()
import train_visium as t
import torch

run = Path(sys.argv[1])
cfg = json.loads((run / "metrics.json").read_text())
args = argparse.Namespace(**cfg["parameters"])
args.tokenizer = getattr(args, "tokenizer", "bpe")
args.uni_checkpoint = Path(args.uni_checkpoint)
db = t.duckdb.connect(args.db, read_only=True)
db.execute("set threads=1")
db.execute("set memory_limit='1GB'")
settings = json.loads(db.execute("from settings").fetchone()[0])
ids = json.loads((run / "splits.json").read_text())["test"]
rows = db.execute(
    "select bin_id,x,y,target_log1p from samples where bin_id in (select unnest(?))",
    [ids],
).fetchall()
byid = {r[0]: r for r in rows}
print("loading", len(rows))
batch = t.load_batch(
    db, settings, t.Image.open(settings["image"]), args, [byid[i] for i in ids]
)
print("loaded")
model = t.VisiumModel(args, 3)
t.restore_weights(
    {n: p for n, p in model.named_parameters() if p.requires_grad},
    torch.load(run / "best_trainable.pt", map_location="cpu", weights_only=True),
)
model.to("cuda").eval()
features = []
model.gate.register_forward_pre_hook(lambda m, x: features.append(x[0]))
with torch.no_grad(), open(out / (run.name + ".csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow("id x y Mbp Plp1 Snap25 p1 p2 p3 S Q I dS dQ dI".split())
    for i in range(0, len(batch), 8):
        b = batch[i : i + 8]
        pred = model(b)
        h = features.pop().reshape(len(b), 3, -1)
        logits = model.gate(h.flatten(1))
        features.clear()
        y = torch.stack([v[3] for v in b]).cuda()
        loss = (pred - y).square().mean(1)
        deltas = []
        for j in range(3):
            z = logits.clone()
            z[:, j] = -torch.inf
            q = model.head((h * z.softmax(-1)[:, :, None]).flatten(1))
            deltas.append((q - y).square().mean(1) - loss)
        for item, vals in zip(
            b, torch.cat([pred, logits.softmax(-1), torch.stack(deltas, 1)], 1).tolist()
        ):
            w.writerow([item[0], *byid[item[0]][1:3], *item[3].tolist(), *vals])
        if i % 128 == 0:
            print(i)
