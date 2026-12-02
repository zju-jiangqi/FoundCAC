import torch
from torch import nn
from torch.nn import functional as F

from basicsr.archs.swinir_arch import RSTB
from basicsr.utils.registry import ARCH_REGISTRY


class NormLayer(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.norm = nn.GroupNorm(32, channels, eps=1e-6)

    def forward(self, x):
        return self.norm(x)


class ResBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv = nn.Sequential(
            NormLayer(channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(channels, channels, 3, padding=1),
            NormLayer(channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(channels, channels, 3, padding=1),
        )

    def forward(self, x):
        return self.conv(x) + x


class MultiScaleEncoder(nn.Module):
    def __init__(self, channels, in_channels=3, residual_blocks=True):
        super().__init__()
        self.in_conv = nn.Conv2d(in_channels, channels[0], 4, padding=1)
        self.blocks = nn.ModuleList()
        for source, target in zip(channels, channels[1:]):
            layers = [nn.Conv2d(source, target, 3, stride=2, padding=1)]
            if residual_blocks:
                layers.extend((ResBlock(target), ResBlock(target)))
            self.blocks.append(nn.Sequential(*layers))

    def forward(self, x):
        x = self.in_conv(x)
        for block in self.blocks:
            x = block(x)
        return x


class MultiScaleDecoder(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.upsampler = nn.Sequential(
            *(
                nn.Sequential(
                    nn.Upsample(scale_factor=2),
                    nn.Conv2d(in_channels, out_channels, 3, padding=1),
                    ResBlock(out_channels),
                    ResBlock(out_channels),
                )
                for in_channels, out_channels in zip(channels, channels[1:])
            )
        )

    def forward(self, x):
        return self.upsampler(x)


class VectorQuantizer(nn.Module):
    def __init__(self, entries, embedding_dim):
        super().__init__()
        self.embedding = nn.Embedding(entries, embedding_dim)
        nn.init.uniform_(self.embedding.weight, -1.0 / entries, 1.0 / entries)

    def nearest_indices(self, tokens):
        codebook = self.embedding.weight
        distances = tokens.square().sum(dim=-1, keepdim=True) + codebook.square().sum(dim=1)
        distances = distances - 2 * torch.matmul(tokens, codebook.t())
        return distances.argmin(dim=-1)

    def forward(self, features, gt_indices=None):
        features = features.permute(0, 2, 3, 1).contiguous()
        tokens = features.view(-1, self.embedding.embedding_dim)
        indices = self.nearest_indices(tokens)
        quantized = self.embedding(indices).view_as(features)

        loss = None
        if self.training:
            if gt_indices is None:
                loss = F.mse_loss(quantized, features.detach()) + 0.25 * F.mse_loss(features, quantized.detach())
            else:
                target = self.embedding(gt_indices.flatten()).view_as(features).detach()
                loss = 0.25 * F.mse_loss(features, target)
                batch = features.shape[0]
                pred = features.reshape(batch, -1, self.embedding.embedding_dim)
                ref = target.reshape_as(pred)
                pred_gram = pred.transpose(1, 2) @ pred / pred.shape[1]
                ref_gram = ref.transpose(1, 2) @ ref / ref.shape[1]
                loss = loss + F.mse_loss(pred_gram, ref_gram)

        # Keep the original straight-through expression and its floating-point rounding.
        quantized = features + (quantized - features).detach()
        return quantized.permute(0, 3, 1, 2).contiguous(), loss


class CombineQuantBlock(nn.Module):
    def __init__(self, embedding_dim, channels):
        super().__init__()
        self.conv = nn.Conv2d(embedding_dim, channels, 3, padding=1)

    def forward(self, x):
        return self.conv(x)


class SwinLayers(nn.Module):
    def __init__(self):
        super().__init__()
        self.swin_blks = nn.ModuleList(RSTB(256, (32, 32), 6, 8, 8) for _ in range(4))

    def forward(self, x):
        batch, channels, height, width = x.shape
        x = x.reshape(batch, channels, height * width).transpose(1, 2)
        for block in self.swin_blks:
            x = block(x, (height, width))
        return x.transpose(1, 2).reshape(batch, channels, height, width)


CHANNELS = (64, 128, 256, 256)


def build_psf_encoder():
    return MultiScaleEncoder(CHANNELS, in_channels=67, residual_blocks=False)


@ARCH_REGISTRY.register()
class UniCAC_VQ_gtpsfmap(nn.Module):
    def __init__(self, psf_source="rgb", codebook_params=((32, 1024, 512),)):
        super().__init__()
        (grid, entries, embedding_dim), = codebook_params
        if grid != 32 or psf_source not in {"gt", "rgb"}:
            raise ValueError("FoundCAC requires codebook grid 32 and psf_source gt or rgb")
        self.psf_source = psf_source
        self.cac_encoder = MultiScaleEncoder(CHANNELS)
        if psf_source == "gt":
            self.psf_encoder = build_psf_encoder()
        else:
            self.predict_encoder = MultiScaleEncoder(CHANNELS)
        self.before_quant_group = nn.ModuleList([nn.Conv2d(CHANNELS[-1], embedding_dim, 1)])
        self.quantize_group = nn.ModuleList([VectorQuantizer(entries, embedding_dim)])
        self.after_quant_group = nn.ModuleList([CombineQuantBlock(embedding_dim, CHANNELS[-1])])
        self.fuse_conv = nn.Conv2d(512, 256, 1)
        self.swin_block = SwinLayers()
        self.cacdecoder = MultiScaleDecoder(CHANNELS[::-1])
        self.cac_out_conv = nn.Conv2d(64, 3, 3, padding=1)

    def forward(self, x, psf=None, gt_indices=None):
        image_features = self.cac_encoder(x)
        psf_features = self.psf_encoder(psf) if self.psf_source == "gt" else self.predict_encoder(x)
        psf_features = self.before_quant_group[0](psf_features)
        quantized, loss = self.quantize_group[0](psf_features, gt_indices)
        psf_features = self.after_quant_group[0](quantized)
        x = self.fuse_conv(torch.cat((image_features, psf_features), dim=1))
        return self.cac_out_conv(self.cacdecoder(self.swin_block(x))), loss

    def test(self, x, psf=None):
        height, width = x.shape[-2:]
        # Swin windows cover 64 input pixels at the 1/8 bottleneck resolution.
        padded_height, padded_width = ((size // 64 + 1) * 64 for size in (height, width))
        while x.shape[-2] < padded_height:
            x = torch.cat((x, x.flip((-2,))), dim=-2)[:, :, :padded_height, :]
            if psf is not None:
                psf = torch.cat((psf, psf.flip((-2,))), dim=-2)[:, :, :padded_height, :]
        while x.shape[-1] < padded_width:
            x = torch.cat((x, x.flip((-1,))), dim=-1)[:, :, :, :padded_width]
            if psf is not None:
                psf = torch.cat((psf, psf.flip((-1,))), dim=-1)[:, :, :, :padded_width]
        output, _ = self(x, psf)
        return output[..., :height, :width]


@ARCH_REGISTRY.register()
class UniCAC_VQ_gtpsfmap_stage2(nn.Module):
    """Training teacher that encodes GT PSF maps into Stage 1 codebook indices."""

    def __init__(self, codebook_params):
        super().__init__()
        (_, entries, embedding_dim), = codebook_params
        self.psf_encoder = build_psf_encoder()
        self.before_quant_group = nn.ModuleList([nn.Conv2d(CHANNELS[-1], embedding_dim, 1)])
        self.quantize_group = nn.ModuleList([VectorQuantizer(entries, embedding_dim)])

    @torch.no_grad()
    def forward(self, psf):
        features = self.before_quant_group[0](self.psf_encoder(psf))
        batch, channels, height, width = features.shape
        tokens = features.permute(0, 2, 3, 1).reshape(-1, channels)
        return self.quantize_group[0].nearest_indices(tokens).reshape(batch, 1, height, width)
