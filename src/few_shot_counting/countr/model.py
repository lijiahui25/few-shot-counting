"""CounTR ViT-B/16 and its masked autoencoder, with upstream state dict names."""

from argparse import Namespace
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


def load_weights(path: Path):
    # The released FSC147.pth also stores the training arguments and Adam state.
    with torch.serialization.safe_globals([Namespace]):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    return checkpoint.get("model", checkpoint)


def position_embedding(dim):
    coords = torch.arange(24, dtype=torch.float64)
    y, x = torch.meshgrid(coords, coords, indexing="ij")
    frequencies = 10000 ** (-torch.arange(dim // 4, dtype=torch.float64) / (dim // 4))
    angles = torch.outer(torch.cat([x.flatten(), y.flatten()]), frequencies)
    horizontal, vertical = angles.chunk(2)
    return torch.cat([horizontal.sin(), horizontal.cos(), vertical.sin(), vertical.cos()], 1).float()[None]


class PatchEmbed(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Conv2d(3, 768, 16, stride=16)
        nn.init.xavier_uniform_(self.proj.weight.flatten(1))

    def forward(self, images):
        if images.shape[-2:] != (384, 384):
            raise ValueError("CounTR expects 384×384 windows")
        return self.proj(images).flatten(2).transpose(1, 2)


class Attention(nn.Module):
    def __init__(self, dim, heads, *, cross=False):
        super().__init__()
        self.heads = heads
        if cross:
            self.wq = nn.Linear(dim, dim)
            self.wk = nn.Linear(dim, dim)
            self.wv = nn.Linear(dim, dim)
        else:
            self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x, exemplars=None):
        if exemplars is None:
            q, k, v = self.qkv(x).chunk(3, dim=-1)
        else:
            q, k, v = self.wq(x), self.wk(exemplars), self.wv(exemplars)
        q, k, v = (t.unflatten(-1, (self.heads, -1)).transpose(1, 2) for t in (q, k, v))
        output = F.scaled_dot_product_attention(q, k, v)
        return self.proj(output.transpose(1, 2).flatten(2))


class MLP(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.fc1 = nn.Linear(dim, 4 * dim)
        self.fc2 = nn.Linear(4 * dim, dim)

    def forward(self, x):
        return self.fc2(F.gelu(self.fc1(x)))


class Block(nn.Module):
    def __init__(self, dim, heads, *, cross=False):
        super().__init__()
        if cross:
            self.norm0 = nn.LayerNorm(dim, eps=1e-6)
            self.selfattn = Attention(dim, heads)
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = Attention(dim, heads, cross=cross)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = MLP(dim)

    def forward(self, x, exemplars=None):
        if exemplars is not None:
            x = x + self.selfattn(self.norm0(x))
        x = x + self.attn(self.norm1(x), exemplars)
        return x + self.mlp(self.norm2(x))


def init_linear(module):
    if isinstance(module, nn.Linear):
        nn.init.xavier_uniform_(module.weight)
        nn.init.zeros_(module.bias)


class EncoderDecoder(nn.Module):
    def __init__(self, *, counting):
        super().__init__()
        self.patch_embed = PatchEmbed()
        self.register_buffer("pos_embed", position_embedding(768))
        self.blocks = nn.Sequential(*(Block(768, 12) for _ in range(12)))
        self.norm = nn.LayerNorm(768, eps=1e-6)
        self.decoder_embed = nn.Linear(768, 512)
        self.register_buffer("decoder_pos_embed", position_embedding(512))
        self.decoder_blocks = nn.ModuleList(
            Block(512, 16, cross=counting) for _ in range(2 if counting else 8)
        )
        self.decoder_norm = nn.LayerNorm(512, eps=1e-6)


class MaskedAutoencoder(EncoderDecoder):
    def __init__(self):
        super().__init__(counting=False)
        self.mask_token = nn.Parameter(torch.empty(1, 1, 512))
        nn.init.normal_(self.mask_token, std=0.02)
        self.decoder_pred = nn.Linear(512, 16 * 16 * 3)
        self.apply(init_linear)

    @classmethod
    def from_checkpoint(cls, path: Path):
        model = cls()
        state = load_weights(path).copy()
        # Meta MAE uses a CLS token and a 14×14 grid. CounTR uses a fixed
        # 24×24 sinusoidal grid without CLS for both encoder and decoder.
        state.pop("cls_token", None)
        state["pos_embed"] = model.pos_embed
        state["decoder_pos_embed"] = model.decoder_pos_embed
        model.load_state_dict(state, strict=True)
        return model

    def forward(self, images):
        tokens = self.patch_embed(images) + self.pos_embed
        batch, length, dim = tokens.shape
        order = torch.rand(batch, length, device=images.device).argsort(dim=1)
        keep = order[:, :length // 2]
        visible = tokens.gather(1, keep.unsqueeze(-1).expand(-1, -1, dim))
        encoded = self.decoder_embed(self.norm(self.blocks(visible)))
        masks = self.mask_token.expand(batch, length // 2, -1)
        restore = order.argsort(dim=1).unsqueeze(-1).expand(-1, -1, 512)
        x = torch.cat([encoded, masks], 1).gather(1, restore) + self.decoder_pos_embed
        for block in self.decoder_blocks:
            x = block(x)
        return self.decoder_pred(self.decoder_norm(x))


def exemplar_layer(inputs, outputs, *, last=False):
    return nn.Sequential(
        nn.Conv2d(inputs, outputs, 3, padding=1),
        nn.InstanceNorm2d(outputs),
        nn.ReLU(inplace=True),
        nn.AdaptiveAvgPool2d(1) if last else nn.MaxPool2d(2),
    )


def density_layer(inputs, *, last=False):
    layers = [nn.Conv2d(inputs, 256, 3, padding=1), nn.GroupNorm(8, 256), nn.ReLU(inplace=True)]
    if last:
        layers.append(nn.Conv2d(256, 1, 1))
    return nn.Sequential(*layers)


class CounTR(EncoderDecoder):
    """Map RGB windows and optional [B, K, 3, 64, 64] exemplars to scaled densities."""

    def __init__(self):
        super().__init__(counting=True)
        self.shot_token = nn.Parameter(torch.empty(512))
        nn.init.normal_(self.shot_token, std=0.02)
        self.decoder_proj1 = exemplar_layer(3, 64)
        self.decoder_proj2 = exemplar_layer(64, 128)
        self.decoder_proj3 = exemplar_layer(128, 256)
        self.decoder_proj4 = exemplar_layer(256, 512, last=True)
        self.decode_head0 = density_layer(512)
        self.decode_head1 = density_layer(256)
        self.decode_head2 = density_layer(256)
        self.decode_head3 = density_layer(256, last=True)
        self.apply(init_linear)
        # The supervised release runs the image encoder under no_grad.
        for module in (self.patch_embed, self.blocks, self.norm):
            module.requires_grad_(False)

    @classmethod
    def from_checkpoint(cls, path: Path):
        model = cls()
        model.load_state_dict(load_weights(path))
        return model

    def initialize_from_mae(self, path: Path):
        state = load_weights(path)
        if "mask_token" not in state:
            raise ValueError("Expected an MAE pretraining checkpoint")
        # As upstream, transfer all matching tensors, including shared decoder projections.
        target = self.state_dict()
        for key in target:
            if key in state:
                target[key] = state[key]
            elif key.startswith(("patch_embed.", "blocks.", "norm.")):
                raise ValueError(f"Missing encoder weight: {key}")
        self.load_state_dict(target)

    def forward(self, images, boxes=None, shot_num=None):
        batch = images.shape[0]
        available = 0 if boxes is None else boxes.shape[1]
        shots = available if shot_num is None else shot_num
        if not 0 <= shots <= available:
            raise ValueError(f"Requested {shots} exemplars, received {available}")
        x = self.patch_embed(images) + self.pos_embed
        x = self.decoder_embed(self.norm(self.blocks(x))) + self.decoder_pos_embed
        if shots:
            y = boxes[:, :shots].flatten(0, 1)
            y = self.decoder_proj2(self.decoder_proj1(y))
            y = self.decoder_proj4(self.decoder_proj3(y)).reshape(batch, shots, 512)
        else:
            y = self.shot_token.expand(batch, 1, -1)
        for block in self.decoder_blocks:
            x = block(x, y)
        x = self.decoder_norm(x).transpose(1, 2).reshape(batch, 512, 24, 24)
        for head in (self.decode_head0, self.decode_head1, self.decode_head2, self.decode_head3):
            x = F.interpolate(head(x), scale_factor=2, mode="bilinear", align_corners=False)
        return x.squeeze(1)
