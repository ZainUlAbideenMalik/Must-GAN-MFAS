"""Runnable tri-modal spoof-trace research baseline, not the published MuST-GAN."""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F
from torch.utils.data import ConcatDataset, DataLoader, Dataset


class ManifestDataset(Dataset):
    """Read four-column RGB/depth/IR/label manifests (1 = bona fide)."""

    def __init__(self, root, manifest, size=128):
        self.root = Path(root).resolve()
        self.size = size
        self.rows = []
        for number, line in enumerate(Path(manifest).read_text().splitlines(), 1):
            if not line.strip():
                continue
            parts = line.split()
            if len(parts) != 4 or parts[3] not in {"0", "1"}:
                raise ValueError(f"{manifest}:{number}: expected RGB depth IR label")
            paths = []
            for name in parts[:3]:
                if Path(name).suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                    raise ValueError(f"{manifest}:{number}: expected three image paths, got {name!r}")
                path = (self.root / name).resolve()
                if not path.is_relative_to(self.root):
                    raise ValueError(f"path escapes data root: {name}")
                paths.append(path)
            self.rows.append((paths, int(parts[3])))
        if not self.rows:
            raise ValueError(f"empty manifest: {manifest}")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        paths, label = self.rows[index]
        images = []
        for path, mode in zip(paths, ("RGB", "L", "L")):
            with Image.open(path) as image:
                image = image.convert(mode).resize((self.size, self.size))
                array = np.asarray(image, dtype=np.float32).copy() / 255.0
            if mode == "L":
                array = array[None, :, :]
            else:
                array = array.transpose(2, 0, 1)
            images.append(torch.from_numpy(array))
        return images[0], images[1], images[2], torch.tensor(label)


class Encoder(nn.Module):
    def __init__(self, channels, width):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(channels, width, 5, 2, 2), nn.BatchNorm2d(width), nn.GELU(),
            nn.Conv2d(width, width, 3, 2, 1), nn.BatchNorm2d(width), nn.GELU(),
            nn.Conv2d(width, width, 3, 1, 1), nn.BatchNorm2d(width), nn.GELU(),
        )

    def forward(self, image):
        return self.net(image)


class TraceModel(nn.Module):
    """Three encoders, cross-modal channel gate, trace heads, classifier."""

    def __init__(self, width=32):
        super().__init__()
        self.encoders = nn.ModuleList([Encoder(c, width) for c in (3, 1, 1)])
        self.gate = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                                  nn.Linear(3 * width, 3 * width), nn.Sigmoid())
        self.trace_heads = nn.ModuleList([nn.Conv2d(width, c, 1) for c in (3, 1, 1)])
        self.classifier = nn.Sequential(nn.Linear(3 * width, width), nn.GELU(),
                                        nn.Linear(width, 2))

    def forward(self, images):
        features = [encoder(image) for encoder, image in zip(self.encoders, images)]
        stacked = torch.cat(features, dim=1)
        weights = self.gate(stacked).reshape(-1, 3, features[0].shape[1], 1, 1)
        fused = [feature * weights[:, i] for i, feature in enumerate(features)]
        logits = self.classifier(torch.cat([x.mean(dim=(2, 3)) for x in fused], dim=1))
        traces = [torch.tanh(F.interpolate(head(feature), size=original.shape[-2:],
                                          mode="bilinear", align_corners=False))
                  for head, feature, original in zip(self.trace_heads, fused, images)]
        return logits, traces


def train_step(model, batch, optimizer, device):
    images = [x.to(device) for x in batch[:3]]
    labels = batch[3].to(device)
    model.train()
    optimizer.zero_grad(set_to_none=True)
    logits, traces = model(images)
    # Paper-inspired sparse traces: bona fide traces should be near zero.
    live = labels.float().view(-1, 1, 1, 1)
    penalty = sum((trace.abs() * live).mean() + 1e-4 *
                  (trace.abs() * (1 - live)).mean() for trace in traces)
    loss = F.cross_entropy(logits, labels) + 0.25 * penalty
    if not torch.isfinite(loss):
        raise FloatingPointError("non-finite training loss")
    loss.backward()
    optimizer.step()
    return float(loss.detach()), logits.shape, [x.shape for x in traces]


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    scores, labels = [], []
    for batch in loader:
        logits, _ = model([x.to(device) for x in batch[:3]])
        scores.extend(torch.softmax(logits, dim=1)[:, 1].cpu().tolist())
        labels.extend(batch[3].tolist())
    from sklearn.metrics import roc_auc_score
    return {"auc": float(roc_auc_score(labels, scores)), "samples": len(labels)}


def preflight(train, dev):
    train_paths = {str(paths[0]) for ds in train.datasets for paths, _ in ds.rows}
    dev_paths = ({str(paths[0]) for ds in dev.datasets for paths, _ in ds.rows}
                 if dev is not None else set())
    missing = []
    for dataset in list(train.datasets) + (list(dev.datasets) if dev is not None else []):
        for paths, _ in dataset.rows:
            for path in paths:
                if not path.is_file():
                    missing.append(str(path))
    result = {"train_rows": len(train), "dev_rows": len(dev) if dev else 0,
              "shared_rgb_paths": len(train_paths & dev_paths),
              "missing_modality_files": len(missing), "first_missing": missing[:8]}
    print(json.dumps(result), flush=True)
    return not missing and not (train_paths & dev_paths)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--train", nargs="+")
    parser.add_argument("--dev", nargs="+")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--check-data", action="store_true")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--size", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output")
    args = parser.parse_args()
    if not args.train:
        parser.error("at least one --train manifest is required")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cpu" if args.smoke else ("cuda" if torch.cuda.is_available() else "cpu"))
    train = ConcatDataset([ManifestDataset(args.data_root, path, args.size) for path in args.train])
    dev = (ConcatDataset([ManifestDataset(args.data_root, path, args.size)
                          for path in args.dev]) if args.dev else None)
    if args.check_data:
        if not preflight(train, dev):
            raise SystemExit(1)
        return
    model = TraceModel().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=5e-5)
    if args.smoke:
        # Include both classes without reading an entire dataset or claiming a result.
        examples = []
        for ds in train.datasets:
            for i, (_, label) in enumerate(ds.rows):
                if not any(item[3].item() == label for item in examples):
                    examples.append(ds[i])
                if len(examples) == 2:
                    break
            if len(examples) == 2:
                break
        if len(examples) != 2:
            raise ValueError("smoke test needs one bona fide and one attack")
        batch = [torch.stack([item[j] for item in examples]) for j in range(4)]
        loss, shape, traces = train_step(model, batch, optimizer, device)
        print(json.dumps({"smoke": "passed", "loss": loss, "logits": list(shape),
                          "traces": [list(x) for x in traces]}))
        return
    loader = DataLoader(train, batch_size=args.batch_size, shuffle=True, num_workers=2)
    dev = DataLoader(dev, batch_size=args.batch_size) if dev is not None else None
    for epoch in range(args.epochs):
        losses = [train_step(model, batch, optimizer, device)[0] for batch in loader]
        report = {"epoch": epoch + 1, "train_loss": sum(losses) / len(losses)}
        if dev is not None:
            report["source_dev"] = evaluate(model, dev, device)
        print(json.dumps(report), flush=True)
    if args.output:
        torch.save({"model": model.state_dict(), "seed": args.seed,
                    "source_train": args.train, "source_dev": args.dev}, args.output)


if __name__ == "__main__":
    main()
