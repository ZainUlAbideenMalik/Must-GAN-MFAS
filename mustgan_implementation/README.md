# MuST-GAN MFAS implementation

This directory provides training and evaluation code for MuST-GAN MFAS.
The original training code is unavailable; implementation differences are
listed below.

## Setup

Use Python 3.12 with PyTorch, NumPy, Pillow, and scikit-learn. Install a PyTorch
build compatible with your CUDA runtime, or use CPU for the small tensor test.

```sh
python -m pip install numpy pillow scikit-learn
python test_paper.py
```

The test uses synthetic images and a stand-in identity encoder. For actual
training, supply a trusted TorchScript ArcFace encoder and local four-column
manifests (`RGB_path depth_path IR_path label`, with 1 meaning bona fide).
The server run used the InsightFace MS1MV3 ArcFace iResNet-18 backbone as
a replacement for the lost original checkpoint. Convert the weights with
the matching InsightFace architecture in evaluation mode. Obtain weights
from the official model zoo and follow its separate usage terms.

```sh
python train_paper.py --data-root DATA --train TRAIN.txt --dev DEV.txt \
  --arcface-jit ARC_FACE.pt --output RUN --epochs 50 --device cuda:0
python evaluate_surf.py --root DATA --dev DEV.txt --test TEST.txt \
  --checkpoint RUN/last.pt --device cuda:0
```

Use a new output directory per run. Add `--preflight` to check image-path
coverage before training. Use `--resume PATH/last.pt` to continue from a
saved epoch with matching source data, checkpoint, seed, and loss weights.
Omit `--test` for development-only evaluation.

The reconstruction uses style-conditioned local and shifted window attention,
three modality streams, multi-scale discriminators, and separate generator,
discriminator, and trace-consistency updates. Its classifier uses encoder
features, the adversarial objective follows the paper's least-squares equations,
and several architectural and preprocessing choices were reconstructed.
The verified 50-epoch run trained jointly on SURF and CeFA and used six
documented CeFA RGB substitutions. Held-out SURF scoring verified that the
pipeline works; it is not an exact reproduction claim.

No datasets, split lists, checkpoints, or server logs are distributed here.
