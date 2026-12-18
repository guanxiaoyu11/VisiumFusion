"""Train a Visium bin-level MambaNet, DNABERT-2 and UNI2-h expression regressor."""
import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import duckdb
import numpy as np
from PIL import Image
import pod5
import torch
from torch import nn
from torch.nn import functional as F



def load_batch(db, cfg, image, args, bins):
    rows = db.execute(
        """SELECT bin_id,pod5_file,parent_uuid,sequence,reverse
        FROM training_reads WHERE bin_id IN (SELECT unnest(?))
        QUALIFY row_number() OVER(PARTITION BY bin_id ORDER BY parent_uuid,bam_read)<=?
        ORDER BY bin_id,parent_uuid""",
        [[b[0] for b in bins], args.reads_per_bin],
    ).fetchall()
    requests = defaultdict(dict)
    pairs = defaultdict(list)
    for bin_id, path, uid, seq, reverse in rows:
        if reverse:
            seq = seq.translate(str.maketrans("ACGTRYKMSWBDHVN", "TGCAYRMKSWVHDBN"))[
                ::-1
            ]
        mid = max(0, (len(seq) - args.bases) // 2)
        requests[path][uid] = (bin_id, seq[mid : mid + args.bases])
    for path, group in requests.items():
        with pod5.Reader(path) as reader:
            for rec in reader.reads(selection=list(group), missing_ok=False):
                bin_id, seq = group[str(rec.read_id)]
                current = rec.signal_pa
                start = max(0, (len(current) - args.samples) // 2)
                signal = torch.tensor(
                    current[start : start + args.samples], dtype=torch.float32
                )
                signal = (signal - signal.mean()) / signal.std(
                    unbiased=False
                ).clamp_min(1e-5)
                pairs[bin_id].append((signal, seq))
    dataset = []
    size = cfg["patch_size"]
    for key, x, y, label in bins:
        if not pairs[key]:
            raise ValueError(f"No raw reads for {key}")
        left, top = x - size // 2, y - size // 2
        patch = image.crop((left, top, left + size, top + size)).convert("RGB")
        rgb = (
            torch.tensor(np.asarray(patch).copy()).permute(2, 0, 1).float() / 127.5
            - 1
        )
        dataset.append(
            (key, pairs[key], rgb, torch.tensor(label, dtype=torch.float32))
        )
    return dataset


class MambaNet(nn.Module):
    """Mamba-1 style selective scan with input-dependent delta, B, C; CPU reference."""

    def __init__(self, d, state=8):
        super().__init__()
        self.patch = nn.Conv1d(1, d, 32, stride=32)
        self.norm = nn.LayerNorm(d)
        self.in_proj = nn.Linear(d, 2 * d)
        self.conv = nn.Conv1d(d, d, 4, groups=d)
        self.params = nn.Linear(d, 1 + 2 * state, bias=False)
        self.dt = nn.Linear(1, d)
        self.log_a = nn.Parameter(torch.arange(1, state + 1).float().log().repeat(d, 1))
        self.skip = nn.Parameter(torch.ones(d))
        self.out = nn.Linear(d, d)

    def forward(self, signal):
        signal = F.pad(signal, (0, (-signal.numel()) % 32))
        x = self.patch(signal[None, None]).transpose(1, 2)
        u, gate = self.in_proj(self.norm(x)).chunk(2, -1)
        u = F.silu(self.conv(F.pad(u.transpose(1, 2), (3, 0))).transpose(1, 2))
        state_size = self.log_a.size(1)
        step, b, c = self.params(u).split([1, state_size, state_size], dim=-1)
        dt = F.softplus(self.dt(step))
        a = -self.log_a.exp()
        h = u.new_zeros(1, u.size(-1), state_size)
        ys = []
        for t in range(u.size(1)):
            delta = dt[:, t, :, None]
            h = torch.exp(delta * a) * h + delta * b[:, t, None, :] * u[:, t, :, None]
            ys.append((h * c[:, t, None, :]).sum(-1) + self.skip * u[:, t])
        y = torch.stack(ys, dim=1) * F.silu(gate)
        return (x + self.out(y)).mean(1).squeeze(0)


class BaseSequenceEncoder(nn.Module):
    """One token per cDNA base, including one unknown token for ambiguity."""

    _tokens = {base: i for i, base in enumerate("ACGT")}

    def __init__(self, width, max_bases):
        super().__init__()
        self.embedding = nn.Embedding(5, width)
        self.position = nn.Embedding(max_bases, width)
        layer = nn.TransformerEncoderLayer(
            d_model=width, nhead=4, dim_feedforward=4 * width,
            dropout=0.1, activation="gelu", batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=2)
        self.project = nn.Linear(width, width)

    def forward(self, seq):
        ids = [self._tokens.get(base, 4) for base in seq.upper()]
        if not ids:
            raise ValueError("Empty cDNA sequence")
        device = self.embedding.weight.device
        tokens = torch.tensor(ids, dtype=torch.long, device=device)
        positions = torch.arange(tokens.numel(), device=device)
        hidden = self.encoder((self.embedding(tokens) + self.position(positions)).unsqueeze(0))
        return self.project(hidden.mean(dim=1).squeeze(0))


class DNABERT2(nn.Module):
    def __init__(self, path, d, trust):
        super().__init__()
        from transformers import AutoTokenizer, AutoModel, BertConfig

        if not trust:
            raise ValueError('DNABERT-2 requires --trust-local-code for its local model implementation')
        self.tokenizer = AutoTokenizer.from_pretrained(
            path, local_files_only=True, trust_remote_code=trust
        )
        self.encoder = AutoModel.from_pretrained(
            path, config=BertConfig.from_pretrained(path, local_files_only=True),
            local_files_only=True, trust_remote_code=True
        )
        # Use DNABERT-2's built-in PyTorch attention with ALiBi. Its legacy
        # Triton kernel uses tl.dot(trans_b=True), removed in newer Triton.
        implementation = sys.modules[type(self.encoder).__module__]
        if hasattr(implementation, "flash_attn_qkvpacked_func"):
            implementation.flash_attn_qkvpacked_func = None
        self.encoder.requires_grad_(False)
        self.project = nn.Linear(self.encoder.config.hidden_size, d)

    def forward(self, seq):
        self.encoder.eval()
        tokens = self.tokenizer(
            seq, return_tensors="pt", return_special_tokens_mask=True
        )
        special = (
            tokens.pop("special_tokens_mask")[0].bool().to(self.project.weight.device)
        )
        with torch.no_grad():
            output = self.encoder(
                **{k: v.to(self.project.weight.device) for k, v in tokens.items()}
            )
            h = output[0][0]
            if not (~special).any():
                raise ValueError("No nucleotide tokens returned by local tokenizer")
            pooled = h[~special].mean(0)
        return self.project(pooled)


class UNI2h(nn.Module):
    """Frozen UNI2-h ViT-H/14 and a trainable projection."""

    def __init__(self, checkpoint, width):
        super().__init__()
        import timm
        from safetensors.torch import load_file

        self.encoder = timm.create_model(
            "vit_giant_patch14_224", pretrained=False, img_size=224,
            patch_size=14, depth=24, num_heads=24, init_values=1e-5,
            embed_dim=1536, mlp_ratio=2.66667 * 2, num_classes=0,
            no_embed_class=True, mlp_layer=timm.layers.SwiGLUPacked,
            act_layer=nn.SiLU, reg_tokens=8, dynamic_img_size=True,
        )
        if checkpoint.suffix == ".safetensors":
            weights = load_file(str(checkpoint))
        else:
            try:
                weights = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
            except RuntimeError as exc:
                if "mmap can only be used" not in str(exc):
                    raise
                weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
        self.encoder.load_state_dict(weights, strict=True)
        del weights
        self.encoder.requires_grad_(False)
        self.project = nn.Linear(1536, width)
        self.register_buffer("mean", torch.tensor([.485, .456, .406])[None, :, None, None])
        self.register_buffer("std", torch.tensor([.229, .224, .225])[None, :, None, None])

    def forward(self, images):
        self.encoder.eval()
        # The existing dataset loader returns RGB in [-1, 1].
        images = F.interpolate(
            (images + 1) / 2, size=(224, 224), mode="bilinear",
            align_corners=False, antialias=True,
        )
        with torch.no_grad():
            features = self.encoder((images - self.mean) / self.std)
        return self.project(features)


class VisiumModel(nn.Module):
    def __init__(self, args, n_targets):
        super().__init__()
        d = args.width
        self.signal = MambaNet(d, state=args.mamba_state)
        if args.tokenizer == "base":
            self.sequence = BaseSequenceEncoder(d, args.bases)
        else:
            self.sequence = DNABERT2(args.lm_dir, d, args.trust_local_code)
        self.image = UNI2h(args.uni_checkpoint, d)
        self.gate = nn.Linear(3 * d, 3)
        self.fusion_dropout = nn.Dropout(args.dropout)
        self.head = nn.Sequential(
            nn.LayerNorm(3 * d),
            nn.Linear(3 * d, d),
            nn.SiLU(),
            nn.Linear(d, n_targets),
            nn.Softplus(),
        )

    def forward(self, batch):
        device = self.gate.weight.device
        signals, sequences = [], []
        for _, pairs, _, _ in batch:
            s, q = [], []
            for signal, seq in pairs:
                s.append(self.signal(signal.to(device)))
                q.append(self.sequence(seq))
            signals.append(torch.stack(s).mean(0))
            sequences.append(torch.stack(q).mean(0))
        images = self.image(torch.stack([b[2] for b in batch]).to(device))
        features = torch.stack(
            [torch.stack(signals), torch.stack(sequences), images], 1
        )
        gates = self.gate(features.flatten(1)).softmax(-1)
        fused = (features * gates[:, :, None]).flatten(1)
        return self.head(self.fusion_dropout(fused))



def split_bins(db, patch_size, limit, seed):
    bins = db.execute("SELECT bin_id,x,y,target_log1p FROM samples ORDER BY x,y,bin_id").fetchall()
    if len(bins) < 3:
        raise ValueError("Need at least three verified bins")
    cuts = np.quantile([row[1] for row in bins], [0.6, 0.8])
    groups = [[], [], []]
    half = (patch_size + 1) // 2
    for row in bins:
        x = row[1]
        if min(abs(x - cuts)) >= half:
            groups[int(np.searchsorted(cuts, x))].append(row)
    rng = np.random.default_rng(seed)
    for group in groups:
        rng.shuffle(group)
        if limit:
            del group[limit:]
    if not all(groups):
        raise ValueError("Spatial split with nonoverlapping crops has an empty partition")
    return groups


def epoch(db, cfg, image, args, bins, model, optimizer=None, phase="train", *, start=0, total=0.0, on_batch=None):
    model.train(optimizer is not None)
    started = time.monotonic()
    with torch.set_grad_enabled(optimizer is not None):
        for i in range(start, len(bins), args.batch_size):
            batch = load_batch(db, cfg, image, args, bins[i:i+args.batch_size])
            target = torch.stack([item[3] for item in batch]).to(args.device)
            loss = F.mse_loss(model(batch), target)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite expression loss")
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()
            total += loss.item() * len(batch)
            steps = i // args.batch_size + 1
            done = i + len(batch)
            if on_batch is not None:
                on_batch(done, total, steps)
            if args.log_every and (steps % args.log_every == 0 or done == len(bins)):
                print(f"{phase}: {done:,}/{len(bins):,} bins, "
                      f"elapsed={time.monotonic()-started:.0f}s", flush=True)
    return total / len(bins)


def atomic_save(state, path):
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def restore_weights(trainable, weights):
    if trainable.keys() != weights.keys():
        raise ValueError("Checkpoint parameters do not match the current model")
    with torch.no_grad():
        for name, parameter in trainable.items():
            parameter.copy_(weights[name])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--db", type=Path, required=True)
    p.add_argument("--tokenizer", choices=("bpe", "base"), default="bpe")
    p.add_argument("--lm-dir", type=Path)
    p.add_argument("--uni-checkpoint", type=Path, required=True)
    p.add_argument("--trust-local-code", action="store_true")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--image", type=Path)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--bins-per-split", type=int, default=0, help="0 uses all eligible bins")
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--reads-per-bin", type=int, default=2)
    p.add_argument("--samples", type=int, default=2048)
    p.add_argument("--bases", type=int, default=256)
    p.add_argument("--width", type=int, default=32)
    p.add_argument("--mamba-state", type=int, default=8)
    p.add_argument("--lr", type=float, default=0.0003)
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--patience", type=int, default=3,
                   help="Stop after this many epochs without validation improvement (0 disables)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--db-memory-limit", default="1GB")
    p.add_argument("--db-threads", type=int, default=1)
    p.add_argument("--log-every", type=int, default=100)
    recovery = p.add_mutually_exclusive_group()
    recovery.add_argument("--resume", action="store_true", help="Resume last_checkpoint.pt in --out")
    recovery.add_argument("--init-weights", type=Path, help="Start a new run from best_trainable.pt")
    p.add_argument("--save-every", type=int, default=10, help="Save after this many training batches")
    args = p.parse_args()
    if args.save_every < 1:
        p.error("--save-every must be positive")
    if args.db_threads < 1 or args.log_every < 0:
        p.error("db threads must be positive and log interval must be nonnegative")
    if not args.uni_checkpoint.is_file():
        p.error("--uni-checkpoint must name a weight file")
    if args.tokenizer == "bpe" and (
        args.lm_dir is None or not args.lm_dir.is_dir() or not args.trust_local_code
    ):
        p.error("--tokenizer bpe requires --lm-dir and --trust-local-code")
    if args.tokenizer == "base" and args.width % 4:
        p.error("--tokenizer base requires --width divisible by four")
    if min(args.epochs,args.batch_size,args.reads_per_bin,args.samples,args.bases,args.width,args.mamba_state)<1 or args.bins_per_split<0 or args.lr<=0:
        p.error("Invalid training parameters")
    if not 0 <= args.dropout < 1 or args.weight_decay < 0 or args.patience < 0:
        p.error("Invalid dropout, weight decay or patience")
    torch.manual_seed(args.seed)
    with duckdb.connect(str(args.db), read_only=True) as db:
        db.execute("SET memory_limit = ?", [args.db_memory_limit])
        db.execute("SET threads = ?", [args.db_threads])
        cfg = json.loads(db.execute("SELECT config FROM settings").fetchone()[0])
        args.out.mkdir(parents=True, exist_ok=args.resume)
        db.execute("SET temp_directory = ?", [str(args.out.resolve() / "duckdb_spill")])
        train, val, test = split_bins(db, cfg["patch_size"], args.bins_per_split, args.seed)
        split = {name:[r[0] for r in rows] for name,rows in zip(("train","val","test"),(train,val,test))}
        split_path = args.out / "splits.json"
        if args.resume:
            if json.loads(split_path.read_text(encoding="utf-8")) != split:
                raise ValueError("Spatial split changed. Use a new run.")
        else:
            split_path.write_text(json.dumps(split), encoding="utf-8")
        train_mean = np.asarray([row[3] for row in train], dtype=np.float64).mean(axis=0)
        baseline = {}
        for name, rows in (("val", val), ("test", test)):
            errors = np.asarray([row[3] for row in rows], dtype=np.float64) - train_mean
            baseline[f"{name}_mse"] = float(np.mean(errors ** 2))
        counts = {name: len(ids) for name, ids in split.items()}
        print(dict(bins=counts, train_mean_baseline=baseline), flush=True)
        model = VisiumModel(args, len(cfg["targets"])).to(args.device)
        trainable = {name:p for name,p in model.named_parameters() if p.requires_grad}
        optimizer = torch.optim.AdamW(
            trainable.values(), lr=args.lr, weight_decay=args.weight_decay
        )
        parameters = {k: str(v) if isinstance(v, Path) else v for k,v in vars(args).items()}
        ignored = {"resume", "init_weights", "epochs", "log_every", "save_every",
                   "db_memory_limit", "db_threads"}
        signature = {k:v for k,v in parameters.items() if k not in ignored}
        inputs = {args.db, args.uni_checkpoint, Path(args.image or cfg["image"])}
        if args.tokenizer == "bpe":
            inputs.update(path for path in args.lm_dir.rglob("*")
                      if path.is_file() and not any(part.startswith(".") for part in path.relative_to(args.lm_dir).parts))
        signature["inputs"] = sorted((str(path.resolve()), path.stat().st_size, path.stat().st_mtime_ns)
                                     for path in inputs)
        state = dict(epoch=0, consumed=0, total=0.0, order=None, history=[],
                     best=float("inf"), best_epoch=0, best_weights=None, stopped=False)
        latest = args.out / "last_checkpoint.pt"
        checkpoint = args.out / "best_trainable.pt"
        cuda = torch.device(args.device).type == "cuda"

        if args.resume:
            saved = torch.load(latest, map_location="cpu", weights_only=True)
            saved_signature = saved["signature"]
            saved_signature.setdefault("tokenizer", "bpe")
            if saved_signature != signature:
                raise ValueError("Checkpoint inputs or training parameters changed")
            state = saved["progress"]
            restore_weights(trainable, saved["weights"])
            optimizer.load_state_dict(saved["optimizer"])
            torch.set_rng_state(saved["cpu_rng"])
            if cuda:
                torch.cuda.set_rng_state(saved["cuda_rng"], device=args.device)
            del saved
            print(f"Resuming epoch {state['epoch']+1}, "
                  f"{state['consumed']} bins already processed", flush=True)
        elif args.init_weights:
            weights = torch.load(args.init_weights, map_location="cpu", weights_only=True)
            if args.tokenizer == "base" and not any(
                name.startswith("sequence.embedding.") for name in weights
            ):
                p.error("The base encoder requires a base-tokenizer checkpoint or a fresh run")
            restore_weights(trainable, weights)

        def weights_on_cpu():
            return {name: param.detach().cpu().clone() for name,param in trainable.items()}

        def save_progress():
            atomic_save(dict(signature=signature, progress=state, weights=weights_on_cpu(),
                             optimizer=optimizer.state_dict(), cpu_rng=torch.get_rng_state(),
                             cuda_rng=torch.cuda.get_rng_state(args.device) if cuda else None), latest)

        def after_batch(consumed, total, steps):
            state.update(consumed=consumed, total=total)
            if steps % args.save_every == 0 or consumed == len(train):
                save_progress()

        with Image.open(args.image or cfg["image"]) as image:
            image.load()
            while state["epoch"] < args.epochs and not state["stopped"]:
                if state["order"] is None:
                    state["order"] = torch.randperm(len(train)).tolist()
                    save_progress()
                i = state["epoch"] + 1
                loss = epoch(db, cfg, image, args, [train[j] for j in state["order"]],
                             model, optimizer, start=state["consumed"],
                             total=state["total"], on_batch=after_batch)
                score = epoch(db, cfg, image, args, val, model, phase="val")
                state["history"].append(dict(epoch=i, train_mse=loss, val_mse=score))
                print(state["history"][-1], flush=True)
                if score < state["best"]:
                    state.update(best=score, best_epoch=i, best_weights=weights_on_cpu())
                    atomic_save(state["best_weights"], checkpoint)
                elif args.patience and i - state["best_epoch"] >= args.patience:
                    state["stopped"] = True
                    print(f"Early stopping at epoch {i}; best epoch {state['best_epoch']}", flush=True)
                state.update(epoch=i, consumed=0, total=0.0, order=None)
                save_progress()
            if state["best_weights"] is None:
                raise RuntimeError("No completed validation checkpoint")
            restore_weights(trainable, state["best_weights"])
            atomic_save(state["best_weights"], checkpoint)
            test_loss = epoch(db,cfg,image,args,test,model,phase="test")
        result = dict(targets=cfg["targets"], history=state["history"],test_mse=test_loss,
                      best_epoch=state["best_epoch"],best_val_mse=state["best"],bins=counts,
                      train_mean_baseline=baseline,
                      parameters={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()})
        (args.out / "metrics.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
        print(f"Test MSE: {test_loss:.6f} | train-mean baseline: {baseline['test_mse']:.6f}")


if __name__ == "__main__":
    main()
