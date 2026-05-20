from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

try:
    from segment_anything import sam_model_registry
    from segment_anything.modeling.common import LayerNorm2d
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "SAM support requires the pinned segment-anything dependency. "
        "Install with `pip install -e .` from the repository root."
    ) from exc


class MLP(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int, num_layers: int):
        super().__init__()
        self.num_layers = num_layers
        hidden = [hidden_dim] * (num_layers - 1)
        self.layers = nn.ModuleList(nn.Linear(n, k) for n, k in zip([input_dim] + hidden, hidden + [output_dim]))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for idx, layer in enumerate(self.layers):
            x = F.relu(layer(x)) if idx < self.num_layers - 1 else layer(x)
        return x


class SamSemanticSegmenter(nn.Module):
    """No-prompt semantic segmentation head on top of SAM ViT features."""

    def __init__(
        self,
        checkpoint: str | None,
        model_type: str = "vit_b",
        num_classes: int = 9,
        freeze_sam: bool = True,
        mask_scale: int = 1,
    ):
        super().__init__()
        if checkpoint is None:
            raise ValueError("SAM requires a checkpoint path, e.g. sam_ckpt/sam_vit_b_01ec64.pth.")
        self.sam = sam_model_registry[model_type](checkpoint=checkpoint)
        self.num_classes = num_classes
        self.mask_scale = mask_scale
        decoder = self.sam.mask_decoder
        self.transformer = decoder.transformer
        self.iou_token = nn.Embedding(1, decoder.transformer_dim)
        self.mask_tokens = nn.Embedding(decoder.num_mask_tokens, decoder.transformer_dim)
        self.output_upscaling = nn.Sequential(
            nn.ConvTranspose2d(decoder.transformer_dim, decoder.transformer_dim // 4, kernel_size=2, stride=2),
            LayerNorm2d(decoder.transformer_dim // 4),
            nn.GELU(),
            nn.ConvTranspose2d(decoder.transformer_dim // 4, decoder.transformer_dim // 8, kernel_size=2, stride=2),
            nn.GELU(),
        )
        self.output_hypernetworks_mlps = nn.ModuleList(
            [MLP(decoder.transformer_dim, decoder.transformer_dim, decoder.transformer_dim // 8, 3) for _ in range(num_classes)]
        )
        self._copy_decoder_weights()
        if freeze_sam:
            for param in self.sam.parameters():
                param.requires_grad = False
            for module in (self.transformer, self.iou_token, self.mask_tokens, self.output_upscaling):
                for param in module.parameters():
                    param.requires_grad = False

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        batch_size = images.shape[0]
        images = (images - self.sam.pixel_mean) / self.sam.pixel_std
        image_embeddings = self.sam.image_encoder(images)
        sparse_embeddings, dense_embeddings = self.sam.prompt_encoder(points=None, boxes=None, masks=None)
        sparse_embeddings = sparse_embeddings.expand(batch_size, -1, -1)
        dense_embeddings = dense_embeddings.expand(batch_size, -1, -1, -1)
        image_pe = self.sam.prompt_encoder.get_dense_pe().expand(batch_size, -1, -1, -1)

        output_tokens = torch.cat([self.iou_token.weight, self.mask_tokens.weight], dim=0)
        output_tokens = output_tokens.unsqueeze(0).expand(batch_size, -1, -1)
        tokens = torch.cat((output_tokens, sparse_embeddings), dim=1)

        src = image_embeddings + dense_embeddings
        src_shape = src.shape
        hs, src = self.transformer(src, image_pe, tokens)
        mask_tokens_out = hs[:, 1 : 1 + self.mask_tokens.num_embeddings, :]
        mask_token = mask_tokens_out[:, self.mask_scale, :]

        b, c, h, w = src_shape
        src = src.transpose(1, 2).view(b, c, h, w)
        upscaled_embedding = self.output_upscaling(src)
        hyper_in = torch.stack([mlp(mask_token) for mlp in self.output_hypernetworks_mlps], dim=1)
        b, c, h, w = upscaled_embedding.shape
        masks = (hyper_in @ upscaled_embedding.view(b, c, h * w)).view(b, self.num_classes, h, w)
        return F.interpolate(masks, size=images.shape[-2:], mode="bilinear", align_corners=False)

    def _copy_decoder_weights(self) -> None:
        decoder = self.sam.mask_decoder
        self.iou_token.load_state_dict(decoder.iou_token.state_dict())
        self.mask_tokens.load_state_dict(decoder.mask_tokens.state_dict())
        self.output_upscaling.load_state_dict(decoder.output_upscaling.state_dict())
        source_mlps = decoder.output_hypernetworks_mlps
        for idx, mlp in enumerate(self.output_hypernetworks_mlps):
            mlp.load_state_dict(source_mlps[min(idx, len(source_mlps) - 1)].state_dict())
