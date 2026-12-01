"""Score the archived CASIA-SURF split with a source-development cutoff."""

import argparse
import json

import numpy as np
import torch
from sklearn.metrics import roc_auc_score, roc_curve
from torch.utils.data import DataLoader, Subset

from paper_model import TraceGenerator
from train import ManifestDataset


def surf_subset(root, path, size):
    dataset = ManifestDataset(root, path, size)
    prefix = dataset.root / "CASIA-SURF-CROP"
    indices = [i for i, (paths, _) in enumerate(dataset.rows)
               if all(p.is_relative_to(prefix) for p in paths)]
    if not indices:
        raise ValueError(f"No CASIA-SURF samples in {path}")
    return Subset(dataset, indices)


@torch.inference_mode()
def scores(model, dataset, device, batch_size):
    y, s = [], []
    for batch in DataLoader(dataset, batch_size=batch_size):
        logits = model([x.to(device) for x in batch[:3]])["logits"]
        y.extend(batch[3].tolist())
        s.extend(logits.softmax(dim=1)[:, 1].cpu().tolist())
    return np.array(y), np.array(s)


def dev_threshold(y, s, fpr_limit=None):
    fpr, tpr, cutoffs = roc_curve(y, s, drop_intermediate=False)
    if fpr_limit is None:
        return float(cutoffs[np.argmin(abs(fpr - (1 - tpr)))])
    eligible = np.flatnonzero(fpr <= fpr_limit)
    return float(cutoffs[eligible[np.argmax(tpr[eligible])]])


def metrics(y, s, cutoff):
    live = s >= cutoff
    apcer = float(live[y == 0].mean())
    bpcer = float((~live[y == 1]).mean())
    return dict(rows=len(y), apcer=apcer, bpcer=bpcer,
                acer=(apcer + bpcer) / 2, auc=float(roc_auc_score(y, s)))


def main():
    parser = argparse.ArgumentParser()
    for name in ("root", "dev", "checkpoint"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--test")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    size = checkpoint["metadata"]["args"]["size"]
    model = TraceGenerator().to(args.device).eval()
    model.load_state_dict(checkpoint["generator"])
    dev = surf_subset(args.root, args.dev, size)
    dy, ds = scores(model, dev, args.device, args.batch_size)
    cutoff = dev_threshold(dy, ds)
    low_fpr = dev_threshold(dy, ds, 1e-4)
    report = {"epoch": checkpoint["epoch"], "unit": "archived manifest row",
              "dev_eer_cutoff": cutoff, "development": metrics(dy, ds, cutoff)}
    if args.test:
        test = surf_subset(args.root, args.test, size)
        dev_paths = {p for i in dev.indices for p in dev.dataset.rows[i][0]}
        if any(p in dev_paths for i in test.indices for p in test.dataset.rows[i][0]):
            raise ValueError("Development and test share image paths")
        ty, ts = scores(model, test, args.device, args.batch_size)
        report["test"] = metrics(ty, ts, cutoff)
        report["test_at_dev_fpr_1e-4"] = {
            "observed_fpr": float((ts[ty == 0] >= low_fpr).mean()),
            "observed_tpr": float((ts[ty == 1] >= low_fpr).mean()),
        }
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
