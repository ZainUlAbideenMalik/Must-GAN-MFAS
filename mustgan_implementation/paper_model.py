"""Paper-based MuST-GAN reconstruction; not the unavailable original code.

The paper specifies modality streams, style-conditioned local/shifted attention,
cross-modal gates, traces, and six multi-scale discriminators but omits layer
widths and several implementation details. Those choices live here explicitly.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F


def _partition(x, window):
    batch, height, width, channels = x.shape
    return (x.reshape(batch, height // window, window, width // window, window, channels)
            .permute(0, 1, 3, 2, 4, 5)
            .reshape(-1, window * window, channels))


def _reverse(x, batch, height, width, window):
    channels = x.shape[-1]
    return (x.reshape(batch, height // window, width // window, window, window, channels)
            .permute(0, 1, 3, 2, 4, 5)
            .reshape(batch, height, width, channels))


class WindowAttention(nn.Module):
    """Local or shifted-window attention with a cyclic-boundary mask."""

    def __init__(self, channels, heads=2, window=4, shifted=False):
        super().__init__()
        if channels % heads:
            raise ValueError("channels must be divisible by heads")
        self.heads = heads
        self.window = window
        self.shift = window // 2 if shifted else 0
        self.qkv = nn.Linear(channels, channels * 3)
        self.proj = nn.Linear(channels, channels)

    def _mask(self, height, width, device):
        if not self.shift:
            return None
        image = torch.zeros((1, height, width, 1), device=device)
        h_slices = (slice(0, -self.window),
                    slice(-self.window, -self.shift), slice(-self.shift, None))
        w_slices = h_slices
        region = 0
        for hs in h_slices:
            for ws in w_slices:
                image[:, hs, ws, :] = region
                region += 1
        labels = _partition(image, self.window).squeeze(-1)
        different = labels.unsqueeze(1) != labels.unsqueeze(2)
        mask = torch.zeros_like(different, dtype=torch.float32)
        return mask.masked_fill(different, float("-inf"))

    def forward(self, x):
        batch, height, width, channels = x.shape
        pad_h = (-height) % self.window
        pad_w = (-width) % self.window
        x = F.pad(x, (0, 0, 0, pad_w, 0, pad_h))
        padded_h, padded_w = height + pad_h, width + pad_w
        if self.shift:
            x = torch.roll(x, shifts=(-self.shift, -self.shift), dims=(1, 2))
        windows = _partition(x, self.window)
        tokens = self.window * self.window
        qkv = self.qkv(windows).reshape(-1, tokens, 3, self.heads, channels // self.heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        scores = q @ k.transpose(-2, -1) / math.sqrt(channels // self.heads)
        mask = self._mask(padded_h, padded_w, x.device)
        if mask is not None:
            scores = scores + mask.repeat(batch, 1, 1).unsqueeze(1)
        weights = scores.softmax(dim=-1)
        attended = (weights @ v).transpose(1, 2).reshape(-1, tokens, channels)
        x = _reverse(self.proj(attended), batch, padded_h, padded_w, self.window)
        if self.shift:
            x = torch.roll(x, shifts=(self.shift, self.shift), dims=(1, 2))
        return x[:, :height, :width, :]


class StyleSwinBlock(nn.Module):
    """Style-modulated double attention over local and shifted windows."""

    def __init__(self, channels, style_dim, window=4):
        super().__init__()
        if channels % 4:
            raise ValueError("channels must be divisible by four")
        self.norm1 = nn.LayerNorm(channels)
        self.affine1 = nn.Linear(style_dim, channels * 2)
        self.local = WindowAttention(channels // 2, window=window)
        self.shifted = WindowAttention(channels // 2, window=window, shifted=True)
        self.merge = nn.Linear(channels, channels)
        self.norm2 = nn.LayerNorm(channels)
        self.affine2 = nn.Linear(style_dim, channels * 2)
        self.mlp = nn.Sequential(nn.Linear(channels, channels * 4), nn.GELU(),
                                 nn.Linear(channels * 4, channels))

    def _modulate(self, x, norm, affine, style):
        scale, bias = affine(style).chunk(2, dim=-1)
        return norm(x) * (1 + scale[:, None, None, :]) + bias[:, None, None, :]

    def forward(self, image, style):
        x = image.permute(0, 2, 3, 1)
        h = self._modulate(x, self.norm1, self.affine1, style)
        local, shifted = h.chunk(2, dim=-1)
        x = x + self.merge(torch.cat([self.local(local), self.shifted(shifted)], dim=-1))
        x = x + self.mlp(self._modulate(x, self.norm2, self.affine2, style))
        return x.permute(0, 3, 1, 2).contiguous()


class CrossModalFusion(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.channel = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                                     nn.Linear(3 * channels, 3 * channels), nn.Sigmoid())
        self.spatial = nn.Conv2d(3 * channels, 3, 1)

    def forward(self, features):
        merged = torch.cat(features, dim=1)
        weights = self.channel(merged).reshape(-1, 3, features[0].shape[1], 1, 1)
        filtered = [feature * weights[:, i] for i, feature in enumerate(features)]
        spatial = self.spatial(torch.cat(filtered, dim=1)).sigmoid()
        return [(feature + sum(filtered[j] for j in range(3) if j != i))
                * spatial[:, i:i + 1] for i, feature in enumerate(features)]


class TraceGenerator(nn.Module):
    """RGB/depth/IR encoders, fused style-conditioned decoders, and classifiers."""

    def __init__(self, width=32, style_dim=64):
        super().__init__()
        self.style_encoder = nn.Sequential(nn.Linear(5, style_dim), nn.GELU(),
                                           nn.Linear(style_dim, style_dim))
        self.style_mappers = nn.ModuleList([nn.Sequential(nn.Linear(style_dim, style_dim),
                                               nn.GELU(), nn.Linear(style_dim, style_dim))
                                            for _ in range(3)])
        self.stems = nn.ModuleList([nn.Conv2d(c, width, 3, padding=1)
                                    for c in (3, 1, 1)])
        self.down = nn.ModuleList([nn.ModuleList([nn.Conv2d(width, width, 3, 2, 1)
                                                  for _ in range(3)]) for _ in range(3)])
        self.encoder_blocks = nn.ModuleList([nn.ModuleList([
            StyleSwinBlock(width, style_dim) for _ in range(3)]) for _ in range(3)])
        self.decoder_blocks = nn.ModuleList([nn.ModuleList([
            StyleSwinBlock(width, style_dim) for _ in range(3)]) for _ in range(3)])
        self.fusions = nn.ModuleList([CrossModalFusion(width) for _ in range(6)])
        self.trace_heads = nn.ModuleList([nn.Conv2d(width, c, 3, padding=1)
                                          for c in (3, 1, 1)])
        self.encoder_heads = nn.ModuleList([nn.Linear(width, 2) for _ in range(3)])
        self.classifier = nn.Linear(width * 3, 2)
        self.centers = nn.Parameter(torch.zeros(3, 2, width))

    def forward(self, images):
        if len(images) != 3:
            raise ValueError("expected RGB, depth, IR")
        if len({tuple(image.shape[-2:]) for image in images}) != 1:
            raise ValueError("modalities must have aligned spatial dimensions")
        if min(images[0].shape[-2:]) < 32:
            raise ValueError("image sides must be at least 32 pixels")
        style_input = torch.cat([image.mean(dim=(2, 3)) for image in images], dim=1)
        style = self.style_encoder(style_input)
        styles = [mapper(style) for mapper in self.style_mappers]
        features = [stem(image) for stem, image in zip(self.stems, images)]
        skips = [features]
        for level in range(3):
            features = [self.encoder_blocks[i][level](self.down[i][level](feature),
                                                       styles[i])
                        for i, feature in enumerate(features)]
            features = self.fusions[level](features)
            skips.append(features)
        pooled = [feature.mean(dim=(2, 3)) for feature in features]
        encoder_logits = [head(vector) for head, vector in zip(self.encoder_heads, pooled)]
        logits = self.classifier(torch.cat(pooled, dim=1))
        for level, skip in enumerate(reversed(skips[:-1])):
            features = [F.interpolate(feature, size=previous.shape[-2:], mode="bilinear",
                                      align_corners=False) + previous
                        for feature, previous in zip(features, skip)]
            features = [self.decoder_blocks[i][level](feature, styles[i])
                        for i, feature in enumerate(features)]
            features = self.fusions[3 + level](features)
        traces = [torch.tanh(head(feature)) * 0.25
                  for head, feature in zip(self.trace_heads, features)]
        live = [image - trace for image, trace in zip(images, traces)]
        center_vectors = [feature.mean(dim=(2, 3)) for feature in features]
        return {"logits": logits, "encoder_logits": encoder_logits, "traces": traces,
                "live": live, "center_vectors": center_vectors}


class PatchDiscriminator(nn.Module):
    def __init__(self, channels, width=16):
        super().__init__()
        self.stem = nn.Conv2d(channels, width, 3, padding=1)
        self.attention = nn.ModuleList([StyleSwinBlock(width, width) for _ in range(4)])
        self.down = nn.ModuleList([nn.Conv2d(width, width, 3, 2, 1)
                                   for _ in range(4)])
        self.head = nn.Conv2d(width, 1, 1)

    def forward(self, image):
        x = self.stem(image)
        style = x.mean(dim=(2, 3))
        for block, down in zip(self.attention, self.down):
            x = down(block(x, style))
        return self.head(x)


class MultiScaleDiscriminator(nn.Module):
    def __init__(self, channels, width=16):
        super().__init__()
        self.scales = nn.ModuleList([PatchDiscriminator(channels, width)
                                     for _ in range(2)])

    def forward(self, image):
        return [self.scales[0](image),
                self.scales[1](F.avg_pool2d(image, 2))]


class DiscriminatorBank(nn.Module):
    """Independent live/spoof discriminators for each of three modalities."""

    def __init__(self, width=16):
        super().__init__()
        self.live = nn.ModuleList([MultiScaleDiscriminator(c, width) for c in (3, 1, 1)])
        self.spoof = nn.ModuleList([MultiScaleDiscriminator(c, width) for c in (3, 1, 1)])
