"""Compare GeoSSF with frozen SurfFold on CATH 4.2.

The default report uses All (1,120), Short (94) and Single (103).
Passing --chain-set selects the legacy length and chain-count filters.

Example:
    python eval_partitions.py \
        --baseline /path/to/surffold/best_val.pt \
        --head runs/GeoSSF_seed6666/best_head.pt \
        --data /path/to/CATH4.2 \
        --device 0
"""
import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch_geometric.data import DataLoader
from torch.utils.data import Subset

PKG_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PKG_ROOT))
sys.path.insert(0, str(PKG_ROOT / "EPT"))

from dataset.CATHdataset import CATHdataset  # noqa: E402
from dataset.partitions import partition_indices  # noqa: E402
from pronet import ProNet  # noqa: E402
from ept_fusion import GeometryFusionModel, MultiScaleSurfaceFusion  # noqa: E402


@torch.no_grad()
def run_split(model, dataset, indices, device, limit=0):
    if limit:
        indices = indices[:limit]
    loader = DataLoader(Subset(dataset, indices), batch_size=1, shuffle=False)
    total_correct = total_tokens = 0
    losses = []
    for batch in loader:
        batch = batch.to(device)
        logits = model(batch)
        y = batch.y.long()
        losses.append(F.cross_entropy(logits, y).item())
        total_correct += (logits.argmax(dim=1) == y).sum().item()
        total_tokens += y.numel()
    return {
        "n": len(indices),
        "token_acc": 100.0 * total_correct / total_tokens,
        "ppl": float(torch.exp(torch.as_tensor(losses).mean())),
    }


def main():
    p = argparse.ArgumentParser(description="Evaluate GeoSSF and the SurfFold baseline on CATH 4.2 test partitions.")
    p.add_argument("--baseline", required=True)
    p.add_argument("--head", required=True)
    p.add_argument("--data", required=True)
    p.add_argument(
        "--chain-set", metavar="JSONL",
        help="Use legacy length and chain-count filters instead of the predefined CATH subsets.",
    )
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--out", default="")
    p.add_argument("--limit", type=int, default=0, help="debug: evaluate first N proteins per partition")
    args = p.parse_args()

    device = torch.device(f"cuda:{args.device}")
    baseline = ProNet(level="allatom", num_blocks=1, hidden_channels=128,
                      out_channels=128, cutoff=10.0, dropout=0.5,
                      data_augment_eachlayer=False, euler_noise=False)
    baseline.load_state_dict(torch.load(args.baseline, map_location="cpu")["model_state_dict"])
    baseline.to(device).requires_grad_(False).eval()

    fusion = MultiScaleSurfaceFusion(128, 10.0).to(device)
    model = GeometryFusionModel(baseline, fusion).to(device)
    head = torch.load(args.head, map_location="cpu")["head"]
    missing, _ = model.load_state_dict(head, strict=False)
    budget = [k for k in missing if k.startswith("fusion.")]
    if budget:
        raise RuntimeError(f"missing fusion weights: {budget[:5]}")
    model.eval()

    ds = CATHdataset(root=args.data, split="test", task="all")
    ids = list(ds.data.id)
    report = {}
    for part, idx in partition_indices(ids, args.chain_set).items():
        for name, candidate in (("baseline", baseline), ("model", model)):
            res = run_split(candidate, ds, idx, device, limit=args.limit)
            report[f"{name}/{part}"] = res
            print(name, part, json.dumps({k: round(v, 4) if isinstance(v, float) else v
                                          for k, v in res.items()}), flush=True)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(report, f, indent=2)


if __name__ == "__main__":
    main()
