"""Auditable paper-based MuST-GAN training reconstruction.

This is not the lost original implementation. A full run requires complete
source manifests and a pretrained, differentiable TorchScript ArcFace encoder.
"""

import argparse
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import ConcatDataset, DataLoader, Sampler

from paper_model import DiscriminatorBank, TraceGenerator
from train import ManifestDataset, preflight


ALPHAS = {"adv": 0.25, "intensity": 100.0, "encoder": 1.0,
          "identity": 100.0, "classifier": 1.0, "center": 10.0,
          "discriminator": 1.0, "consistency": 1.0}


class BalancedBatches(Sampler):
    """Every GAN update contains bona fide and attack images."""

    def __init__(self, dataset, batch_size, seed):
        if batch_size < 2 or batch_size % 2:
            raise ValueError("batch size must be even and at least two")
        labels = [label for subset in dataset.datasets for _, label in subset.rows]
        self.live = [i for i, label in enumerate(labels) if label == 1]
        self.spoof = [i for i, label in enumerate(labels) if label == 0]
        if not self.live or not self.spoof:
            raise ValueError("both bona fide and attack rows are required")
        self.batch_size = batch_size
        self.seed = seed
        self.epoch = 0
        self.length = max(1, len(labels) // batch_size)

    def __len__(self):
        return self.length

    def __iter__(self):
        generator = random.Random(self.seed + self.epoch)
        self.epoch += 1
        half = self.batch_size // 2
        for _ in range(self.length):
            indices = generator.choices(self.live, k=half)
            indices += generator.choices(self.spoof, k=half)
            generator.shuffle(indices)
            yield indices


def _paired(images, labels, traces=None):
    live = [image[labels == 1] for image in images]
    spoof = [image[labels == 0] for image in images]
    count = min(live[0].size(0), spoof[0].size(0))
    if not count:
        raise ValueError("GAN batch must contain live and spoof samples")
    if traces is None:
        return live, spoof, None
    synthetic = [(real[:count] + trace[labels == 0][:count]).clamp(0, 1)
                 for real, trace in zip(live, traces)]
    return live, spoof, synthetic


def _mean_scores(discriminator, image, target):
    return torch.stack([F.mse_loss(score, torch.full_like(score, target))
                        for score in discriminator(image)]).mean()


def discriminator_loss(bank, images, labels, generated):
    live, spoof, synthetic = _paired(images, labels, generated["traces"])
    terms = []
    for index in range(3):
        # The published equations assign zero to real and one to generated.
        terms.extend((_mean_scores(bank.live[index], live[index], 0),
                      _mean_scores(bank.live[index], generated["live"][index].detach(), 1),
                      _mean_scores(bank.spoof[index], spoof[index], 0),
                      _mean_scores(bank.spoof[index], synthetic[index].detach(), 1)))
    return torch.stack(terms).mean()


def generator_adversarial_loss(bank, images, labels, generated):
    _, _, synthetic = _paired(images, labels, generated["traces"])
    terms = []
    for index in range(3):
        terms.extend((_mean_scores(bank.live[index], generated["live"][index], 0),
                      _mean_scores(bank.spoof[index], synthetic[index], 0)))
    return torch.stack(terms).mean()


def arcface_input(images):
    # ArcFace is RGB-trained; repeating depth/IR is an explicit reconstruction
    # choice because the paper does not specify a non-RGB face encoder.
    if images.shape[1] == 1:
        images = images.repeat(1, 3, 1, 1)
    return F.interpolate(images, size=(112, 112), mode="bilinear",
                         align_corners=False).mul(2).sub(1)


def generator_losses(generator, bank, arcface, images, labels, generated):
    live = labels == 1
    spoof = ~live
    zero = images[0].new_zeros(())
    intensity = zero
    identity = zero
    center = zero
    for index in range(3):
        trace = generated["traces"][index]
        intensity = intensity + trace[live].abs().mean() + 1e-4 * trace[spoof].abs().mean()
        with torch.no_grad():
            original_embedding = arcface(arcface_input(images[index]))
        reconstructed_embedding = arcface(arcface_input(generated["live"][index]))
        identity = identity + F.mse_loss(reconstructed_embedding,
                                         original_embedding.detach())
        # Paper center indexing: zero is bona fide, one is spoof.
        selected = generator.centers[index, 1 - labels]
        center = center + 0.5 * (generated["center_vectors"][index] - selected).square().sum(1).mean()
    losses = {"adv": generator_adversarial_loss(bank, images, labels, generated),
              "intensity": intensity,
              "encoder": torch.stack([F.cross_entropy(output, labels)
                                      for output in generated["encoder_logits"]]).mean(),
              "identity": identity,
              "classifier": F.cross_entropy(generated["logits"], labels),
              "center": center}
    return losses, sum(ALPHAS[name] * loss for name, loss in losses.items())


def consistency_loss(generator, images, labels):
    with torch.no_grad():
        traces = generator(images)["traces"]
        _, _, synthetic = _paired(images, labels, traces)
        targets = [trace[labels == 0][:synthetic[0].size(0)].detach() for trace in traces]
    regenerated = generator(synthetic)["traces"]
    return torch.stack([F.mse_loss(current, target)
                        for current, target in zip(regenerated, targets)]).mean()


def train_step(generator, bank, arcface, images, labels, gen_opt, disc_opt):
    generator.train()
    bank.train()
    with torch.no_grad():
        generated = generator(images)
    disc_opt.zero_grad(set_to_none=True)
    d_loss = ALPHAS["discriminator"] * discriminator_loss(bank, images, labels, generated)
    d_loss.backward()
    disc_opt.step()

    for parameter in bank.parameters():
        parameter.requires_grad_(False)
    gen_opt.zero_grad(set_to_none=True)
    generated = generator(images)
    components, g_loss = generator_losses(generator, bank, arcface, images, labels, generated)
    if not torch.isfinite(g_loss):
        raise FloatingPointError("non-finite generator loss")
    g_loss.backward()
    gen_opt.step()
    for parameter in bank.parameters():
        parameter.requires_grad_(True)

    gen_opt.zero_grad(set_to_none=True)
    c_loss = ALPHAS["consistency"] * consistency_loss(generator, images, labels)
    c_loss.backward()
    gen_opt.step()
    return {"discriminator": float(d_loss.detach()), "generator": float(g_loss.detach()),
            "consistency": float(c_loss.detach()),
            **{name: float(value.detach()) for name, value in components.items()}}


@torch.no_grad()
def validate(generator, loader, device):
    generator.eval()
    scores, targets = [], []
    for batch in loader:
        outputs = generator([item.to(device) for item in batch[:3]])
        scores.extend(outputs["logits"].softmax(dim=1)[:, 1].cpu().tolist())
        targets.extend(batch[3].tolist())
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(targets, scores))


def _hash(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--train", nargs="+", required=True)
    parser.add_argument("--dev", nargs="+", required=True)
    parser.add_argument("--arcface-jit", required=True,
                        help="pretrained differentiable TorchScript ArcFace encoder")
    parser.add_argument("--output", required=True)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    train = ConcatDataset([ManifestDataset(args.data_root, path, args.size)
                           for path in args.train])
    dev = ConcatDataset([ManifestDataset(args.data_root, path, args.size)
                         for path in args.dev])
    valid = preflight(train, dev)
    arcface_path = Path(args.arcface_jit)
    print(json.dumps({"arcface_exists": arcface_path.is_file(),
                      "source_manifests": args.train, "development_manifests": args.dev}), flush=True)
    if not valid or not arcface_path.is_file():
        raise SystemExit("preflight failed: incomplete source data or missing ArcFace model")
    if args.preflight:
        return
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable")
    arcface = torch.jit.load(str(arcface_path), map_location=device).eval()
    for parameter in arcface.parameters():
        parameter.requires_grad_(False)
    generator = TraceGenerator().to(device)
    bank = DiscriminatorBank().to(device)
    gen_opt = torch.optim.Adam(generator.parameters(), lr=5e-5)
    disc_opt = torch.optim.Adam(bank.parameters(), lr=2e-4)
    sampler = BalancedBatches(train, args.batch_size, args.seed)
    loader = DataLoader(train, batch_sampler=sampler, num_workers=args.workers)
    dev_loader = DataLoader(dev, batch_size=args.batch_size, num_workers=args.workers)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    metadata = {"kind": "paper-based reconstruction, not original MuST-GAN code",
                "arcface_sha256": _hash(arcface_path),
                "train_sha256": {path: _hash(path) for path in args.train},
                "dev_sha256": {path: _hash(path) for path in args.dev},
                "seed": args.seed, "alphas": ALPHAS, "args": vars(args)}
    best_auc = float("-inf")
    start = 0
    if args.resume:
        checkpoint = torch.load(args.resume, map_location=device, weights_only=True)
        for key in ("arcface_sha256", "train_sha256", "dev_sha256", "seed", "alphas"):
            if checkpoint["metadata"][key] != metadata[key]:
                raise ValueError(f"Resume configuration differs: {key}")
        generator.load_state_dict(checkpoint["generator"])
        bank.load_state_dict(checkpoint["discriminators"])
        gen_opt.load_state_dict(checkpoint["gen_opt"])
        disc_opt.load_state_dict(checkpoint["disc_opt"])
        start = sampler.epoch = checkpoint["epoch"]
        best_auc = checkpoint.get("best_auc", float("-inf"))
        metadata["resumed_from_epoch"] = start
    metadata["args"]["resume"] = str(args.resume) if args.resume else None
    (output / "run.json").write_text(json.dumps(metadata, indent=2))
    for epoch in range(start, args.epochs):
        totals = {}
        for batch in loader:
            images = [item.to(device) for item in batch[:3]]
            labels = batch[3].to(device)
            report = train_step(generator, bank, arcface, images, labels, gen_opt, disc_opt)
            for name, value in report.items():
                totals[name] = totals.get(name, 0) + value
        auc = validate(generator, dev_loader, device)
        summary = {"epoch": epoch + 1, "source_dev_auc": auc,
                   **{name: value / len(loader) for name, value in totals.items()}}
        print(json.dumps(summary), flush=True)
        checkpoint = {"epoch": epoch + 1, "generator": generator.state_dict(),
                      "discriminators": bank.state_dict(), "gen_opt": gen_opt.state_dict(),
                      "disc_opt": disc_opt.state_dict(), "metadata": metadata}
        checkpoint["best_auc"] = max(auc, best_auc)
        torch.save(checkpoint, output / "last.tmp")
        (output / "last.tmp").replace(output / "last.pt")
        if auc > best_auc:
            best_auc = auc
            torch.save(checkpoint, output / "best_source_dev.pt")


if __name__ == "__main__":
    main()
