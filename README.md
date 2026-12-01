# MuST-GAN MFAS

**Multi-Semantic Spoof Tracer GAN with Transformer Layers for Multi-modal Face Anti-Spoofing**

[Published paper](https://doi.org/10.1093/comjnl/bxaf011) · [Implementation](mustgan_implementation/) · [Citation](#citation) · [Contact](#contact)

MuST-GAN MFAS detects face presentation attacks using aligned RGB, depth, and
infrared inputs. The paper learns modality-specific spoof traces with
style-conditioned attention and cross-modal fusion. Adversarial training
and identity consistency constrain the separation of spoof traces from
the input face.

## Quick Start

Use Python 3.12. Install [PyTorch](https://pytorch.org/get-started/locally/)
for your CPU or CUDA runtime, then run:

```bash
git clone https://github.com/ZainUlAbideenMalik/Must-GAN-MFAS.git
cd Must-GAN-MFAS/mustgan_implementation
python -m pip install numpy pillow scikit-learn
python test_paper.py
```

The synthetic smoke test uses a stand-in identity encoder; actual training
requires a pretrained ArcFace encoder.

## Data and Training

Obtain the datasets under their respective access terms. Prepare plain-text
train, development, and test manifests with one aligned sample per line:

```text
rgb/frame001.jpg depth/frame001.jpg ir/frame001.jpg 1
```

Paths are relative to the data root; `1` is bona fide and `0` is spoof.
Keep development and test splits separate. Provide a trusted, differentiable
TorchScript ArcFace encoder. The verified run used the official InsightFace
MS1MV3 iResNet-18 weights loaded into the matching backbone and exported in
evaluation mode. Obtain the weights from the [InsightFace model zoo](https://github.com/deepinsight/insightface/tree/master/recognition/arcface_torch#model-zoo)
and follow its usage terms.

```bash
python train_paper.py --data-root DATA --train TRAIN.txt --dev DEV.txt --arcface-jit ARCFACE.pt --output RUN --size 128 --batch-size 16 --epochs 50 --device cuda:0
```

Add `--preflight` to check file coverage before training. The trainer saves
`last.pt` and `best_source_dev.pt`. To continue a run, add
`--resume RUN/last.pt`, give it a new output directory, and set `--epochs`
to the desired **total** epoch count.

## CASIA-SURF Evaluation

```bash
python evaluate_surf.py --root DATA --dev DEV.txt --test TEST.txt --checkpoint RUN/last.pt --device cuda:0
```

Use manifests with CASIA-SURF paths under `CASIA-SURF-CROP/`. The evaluator
chooses a cutoff on development scores and applies it unchanged to test
scores. It reports APCER, BPCER, ACER, and AUC per manifest row. Omit
`--test` for development-only scoring.

## Implementation Notes

The original training code is unavailable. This release uses an iResNet-18
identity encoder, a classifier over fused encoder features, and the paper's
least-squares adversarial equations. The verified run used joint
CASIA-SURF/CeFA training and six aligned CeFA RGB preprocessing
substitutions. It validates the training and evaluation pipeline; it does
not claim to reproduce the published scores. Datasets, split lists, and
weights are not distributed here.

## Citation

If you use this code or build on the method, please cite the journal article:

```bibtex
@article{liu2025mustgan,
  author  = {Liu, Shu and Abideen, Zain Ul and Wan, Tongming and
             Shahzad, Inzamam and Waseem, Abbas and Pan, Yushan},
  title   = {{MuST-GAN MFAS}: Multi-semantic spoof tracer {GAN} with
             transformer layers for multi-modal face anti-spoofing},
  journal = {The Computer Journal},
  year    = {2025},
  volume  = {68},
  number  = {8},
  pages   = {891--907},
  doi     = {10.1093/comjnl/bxaf011}
}
```

## Contact

For questions about the code or evaluation, contact **Zain Ul Abideen**
at [zainmalik41023@gmail.com](mailto:zainmalik41023@gmail.com).
