"""ViT-B/16 CLIP-Count, adapted from https://github.com/songrise/CLIP-Count."""

import math
from pathlib import Path

import clip
import torch
from torch import nn
from torchvision.transforms import functional as TF

from .interaction import DensityDecoder, InteractionBlock


class VisualPrompts(nn.Module):
    def __init__(self):
        super().__init__()
        self.visual_prompt = nn.Parameter(torch.empty(10, 20, 768))
        bound = math.sqrt(6 / (3 * 16**2 + 768))
        nn.init.uniform_(self.visual_prompt, -bound, bound)
        self.vpt_proj = nn.Linear(768, 768)
        nn.init.kaiming_normal_(self.vpt_proj.weight, mode="fan_out")
        self.vpt_dropout = nn.Dropout(0.1)
        self.vpt_norm = nn.LayerNorm(768, eps=1e-6)

    def prompts(self, index, batch):
        tokens = self.vpt_proj(self.visual_prompt[index]).expand(batch, -1, -1)
        return self.vpt_dropout(tokens)

    def forward(self, vit, images):
        batch = len(images)
        x = vit.conv1(images).flatten(2).transpose(1, 2)
        cls = vit.class_embedding.expand(batch, 1, -1)
        x = torch.cat((cls, x), dim=1) + vit.positional_embedding
        x = torch.cat((x[:, :1], self.prompts(0, batch), x[:, 1:]), dim=1)
        x = vit.ln_pre(x).transpose(0, 1)
        depth, width, _ = self.visual_prompt.shape
        for i, block in enumerate(vit.transformer.resblocks):
            if 0 < i < depth:
                # The released model reuses prompt 0 in the second block.
                tokens = self.prompts(i - 1, batch).transpose(0, 1)
                x = torch.cat((x[:1], tokens, x[1 + width:]))
            elif i == depth:
                x = torch.cat((x[:1], x[1 + width:]))
            x = block(x)
        return self.vpt_norm(x[1:].transpose(0, 1))


class TextPrompts(nn.Module):
    def __init__(self):
        super().__init__()
        self.learnable_context = nn.Parameter(torch.empty(2, 512))
        nn.init.normal_(self.learnable_context, std=0.02)

    def forward(self, backbone, tokens):
        x = backbone.token_embedding(tokens)
        context = self.learnable_context.expand(len(x), -1, -1)
        x = torch.cat((x[:, :1], context, x[:, 1:-context.size(1)]), dim=1)
        x = x + backbone.positional_embedding
        x = backbone.transformer(x.transpose(0, 1)).transpose(0, 1)
        x = backbone.ln_final(x)
        # Official CoOp pooling uses the EOT index before context insertion.
        pooled = x[torch.arange(len(x), device=x.device), tokens.argmax(dim=-1)]
        return (pooled @ backbone.text_projection).unsqueeze(1)


class CLIPCount(nn.Module):
    def __init__(self, clip_weights: Path | None = None, *, decoder_head=8, antialias=True):
        super().__init__()
        self.config = {"decoder_head": decoder_head, "antialias": antialias}
        source = str(clip_weights) if clip_weights else "ViT-B/16"
        self.clip, _ = clip.load(source, device="cpu", download_root="checkpoints")
        self.clip.requires_grad_(False)
        self.img_encoder = VisualPrompts()
        self.text_encoder = TextPrompts()
        self.patch_feat_proj = nn.Linear(768, 512)
        self.patch_feat_proj_contrast = nn.Linear(768, 512)
        nn.init.xavier_normal_(self.patch_feat_proj.weight)
        positions = torch.arange(196)[:, None]
        frequencies = torch.exp(torch.arange(0, 512, 2) * (-math.log(10000) / 512))
        angles = positions * frequencies
        encoding = torch.stack((angles.sin(), angles.cos()), dim=-1).reshape(1, 196, 512)
        self.register_buffer("patch_emb_pos_embed", encoding)
        self.fim_blocks = nn.ModuleList([
            InteractionBlock(decoder_head), InteractionBlock(decoder_head, upsample=True)
        ])
        self.density_decoder = DensityDecoder()

    def forward(self, images, prompts, *, contrastive=False):
        """Return scaled 384×384 densities, or patch and text features for pretraining."""
        tokens = clip.tokenize(prompts).to(images.device)
        if len(tokens) != len(images):
            raise ValueError("Expected one text prompt per image")
        text = self.text_encoder(self.clip, tokens)
        images = TF.resize(images, [224, 224], antialias=self.config["antialias"])
        images = TF.normalize(images, (0.48145466, 0.4578275, 0.40821073),
                              (0.26862954, 0.26130258, 0.27577711))
        patches = self.img_encoder(self.clip.visual, images)
        if contrastive:
            return self.patch_feat_proj_contrast(patches), text
        x = self.patch_feat_proj(patches) + self.patch_emb_pos_embed
        coarse = self.fim_blocks[0](x, text)
        fine = self.fim_blocks[1](coarse, text)
        return self.density_decoder(coarse, fine)

    def counting_state(self):
        """Keep the frozen OpenAI weights separate from experiment checkpoints."""
        return {k: v for k, v in self.state_dict().items() if not k.startswith("clip.")}

    def load_counting_state(self, state):
        # The release also stores projections and norms unused by hierarchical inference.
        unused = ("img_encoder.context_proj_pre.", "img_encoder.context_proj_post.",
                  "decoder_ln_pre.", "decoder_norm.", "fim_blocks.0.conv0.")
        weights = {k.removeprefix("model."): v for k, v in state.items()}
        weights = {k: v for k, v in weights.items() if not k.startswith(unused)}
        expected = self.counting_state().keys()
        if weights.keys() != expected:
            raise ValueError(f"Missing keys: {expected - weights.keys()}, unexpected: {weights.keys() - expected}")
        self.load_state_dict(weights, strict=False)

    @classmethod
    def from_checkpoint(cls, path, clip_weights=None):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        return cls.from_state(checkpoint, clip_weights)

    @classmethod
    def from_state(cls, checkpoint, clip_weights=None):
        config = checkpoint.get("model_config", {})
        if "hyper_parameters" in checkpoint:
            # Lightning release used torchvision 0.11 tensor Resize without antialiasing.
            config = {"decoder_head": checkpoint["hyper_parameters"]["decoder_head"], "antialias": False}
        model = cls(clip_weights, **config)
        model.load_counting_state(checkpoint.get("state_dict", checkpoint.get("model", checkpoint)))
        return model
