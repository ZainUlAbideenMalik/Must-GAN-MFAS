"""Small tensor tests for the paper-based reconstruction."""

import torch
from torch import nn

from paper_model import DiscriminatorBank, TraceGenerator
from train_paper import train_step


class TestFaceEncoder(nn.Module):
    def forward(self, images):
        return images.mean(dim=(2, 3))


def main():
    torch.manual_seed(4)
    generator = TraceGenerator(width=8, style_dim=16)
    bank = DiscriminatorBank(width=8)
    face = TestFaceEncoder()
    images = [torch.rand(2, channels, 32, 32) for channels in (3, 1, 1)]
    labels = torch.tensor([1, 0])
    output = generator(images)
    assert output["logits"].shape == (2, 2)
    assert [tuple(trace.shape) for trace in output["traces"]] == [
        (2, 3, 32, 32), (2, 1, 32, 32), (2, 1, 32, 32)]
    assert len(bank.live) == len(bank.spoof) == 3
    gen_opt = torch.optim.Adam(generator.parameters(), lr=1e-5)
    disc_opt = torch.optim.Adam(bank.parameters(), lr=1e-5)
    report = train_step(generator, bank, face, images, labels, gen_opt, disc_opt)
    assert all(torch.isfinite(torch.tensor(value)) for value in report.values())
    print({"status": "pass", "losses": sorted(report),
           "logits": tuple(output["logits"].shape)}, flush=True)


if __name__ == "__main__":
    main()
