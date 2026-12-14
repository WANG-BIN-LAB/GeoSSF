"""Train the GeoSSF point-level fusion head with SurfFold frozen.

Only the fusion head learns. Its zero-initialized residual projection
preserves the frozen predictions at initialization. The final report uses
the predefined CATH 4.2 subsets unless --chain-set selects legacy filters.

Example:
    python train.py \
        --checkpoint /path/to/surffold/best_val.pt \
        --data /path/to/CATH4.2 \
        --output-dir runs/GeoSSF_seed6666 \
        --device 0 --epochs 25 --seed 6666
"""
import argparse
import json
import sys
import time
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Subset
from torch_geometric.data import DataLoader
from tqdm import tqdm

PKG_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PKG_ROOT))
sys.path.insert(0, str(PKG_ROOT / "EPT"))

from dataset.CATHdataset import CATHdataset  # noqa: E402
from dataset.partitions import partition_indices  # noqa: E402
from pronet import ProNet  # noqa: E402
from ept_fusion import GeometryFusionModel, MultiScaleSurfaceFusion  # noqa: E402


def file_hash(path):
    digest = sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def build_model(args, device):
    baseline = ProNet(level="allatom", num_blocks=1, hidden_channels=128,
                      out_channels=128, cutoff=10.0, dropout=0.5,
                      data_augment_eachlayer=False, euler_noise=False)
    baseline.load_state_dict(torch.load(args.checkpoint, map_location="cpu")["model_state_dict"])
    baseline.to(device).requires_grad_(False).eval()
    fusion = MultiScaleSurfaceFusion(128, 10.0).to(device)
    model = GeometryFusionModel(baseline, fusion).to(device)
    return baseline, model


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    losses = []
    correct = tokens = 0
    for batch in loader:
        batch = batch.to(device)
        logits = model(batch)
        y = batch.y.long()
        losses.append(F.cross_entropy(logits, y).item())
        correct += (logits.argmax(dim=1) == y).sum().item()
        tokens += y.numel()
    mean_loss = float(np.mean(losses))
    return mean_loss, float(np.exp(mean_loss)), 100.0 * correct / tokens


def train_epoch(args, model, loader, opt, device):
    model.train()
    total, count = 0.0, 0
    pbar = tqdm(loader, disable=args.disable_tqdm)
    for batch in pbar:
        batch = batch.to(device)
        y = batch.y.long()
        logits = model(batch)
        loss = F.cross_entropy(logits, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        total += loss.item()
        count += 1
        if count % 200 == 0:
            pbar.set_description(f"loss {loss.item():.4f}")
        if args.max_batches and count >= args.max_batches:
            break
    return total / max(count, 1)


@torch.no_grad()
def run_split(model, dataset, indices, device):
    loader = DataLoader(Subset(dataset, indices), batch_size=1, shuffle=False)
    return evaluate(model, loader, device)


def eval_partitions(args, baseline, model, device):
    ds = CATHdataset(root=args.data, split="test", task="all")
    ids = list(ds.data.id)
    report = {}
    for part, idx in partition_indices(ids, args.chain_set).items():
        for name, candidate in (("baseline", baseline), ("model", model)):
            _, ppl, acc = run_split(candidate, ds, idx, device)
            report[f"{name}/{part}"] = {"n": len(idx), "token_acc": acc, "ppl": ppl}
            print(f"{name} {part} n={len(idx)} token_acc={acc:.4f} ppl={ppl:.4f}", flush=True)
    return report


def main():
    p = argparse.ArgumentParser(description="Train the GeoSSF fusion head on a frozen SurfFold backbone.")
    p.add_argument("--checkpoint", required=True, help="Frozen SurfFold best_val.pt")
    p.add_argument("--data", required=True, help="CATH4.2 root with processed/ cache")
    p.add_argument(
        "--chain-set", metavar="JSONL",
        help="Use legacy length and chain-count filters instead of the predefined CATH subsets.",
    )
    p.add_argument("--output-dir", required=True)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=6666)
    p.add_argument("--max-batches", type=int, default=0, help="debug: limit train batches")
    p.add_argument("--skip-test", action="store_true", help="debug: skip final partition eval")
    p.add_argument("--disable-tqdm", action="store_true")
    args = p.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "args.json").write_text(json.dumps(vars(args), indent=2), encoding="utf-8")

    torch.manual_seed(args.seed)
    device = torch.device(f"cuda:{args.device}")
    baseline, model = build_model(args, device)
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=args.lr)

    train_set = CATHdataset(root=args.data, split="train")
    val_set = CATHdataset(root=args.data, split="validation")
    train_loader = DataLoader(train_set, batch_size=1, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=1, shuffle=False)
    print(f"train/val: {len(train_set)}/{len(val_set)}", flush=True)

    identity = file_hash(Path(args.checkpoint))
    best_ppl, best_head = float("inf"), None
    for epoch in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        train_loss = train_epoch(args, model, train_loader, opt, device)
        val_loss, val_ppl, val_acc = evaluate(model, val_loader, device)
        print(f"epoch {epoch}/{args.epochs} train_loss={train_loss:.4f} "
              f"val_ppl={val_ppl:.4f} val_acc={val_acc:.2f} "
              f"time={time.perf_counter() - t0:.0f}s", flush=True)
        if val_ppl < best_ppl:
            best_ppl = val_ppl
            best_head = {k: v.cpu() for k, v in model.state_dict().items()
                         if not k.startswith("baseline.")}
            torch.save({"head": best_head, "epoch": epoch, "val_ppl": val_ppl,
                        "baseline_hash": identity, "args": vars(args)}, out_dir / "best_head.pt")
        if args.max_batches:
            break

    if best_head is None:
        raise RuntimeError("no checkpoint produced")
    if args.skip_test:
        print(f"done (test skipped). best val ppl={best_ppl:.4f}", flush=True)
        return
    model.load_state_dict(best_head, strict=False)
    report = eval_partitions(args, baseline, model, device)
    (out_dir / "test_partitions.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"done. best val ppl={best_ppl:.4f}; results in {out_dir}", flush=True)


if __name__ == "__main__":
    main()
