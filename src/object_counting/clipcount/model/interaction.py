"""Two-scale patch-text interaction from the official CLIP-Count model."""

import torch.nn.functional as F
from torch import nn
from torchvision.ops import StochasticDepth


class Attention(nn.Module):
    def __init__(self, num_heads, cross=False):
        super().__init__()
        if num_heads <= 0 or 512 % num_heads:
            raise ValueError("decoder_head must be a positive divisor of 512")
        self.head_shape = (num_heads, 512 // num_heads)
        if cross:
            self.wq = nn.Linear(512, 512)
            self.wk = nn.Linear(512, 512)
            self.wv = nn.Linear(512, 512)
        else:
            self.qkv = nn.Linear(512, 1536)
        self.proj = nn.Linear(512, 512)
        self.dropout = nn.Dropout(0.1)

    def forward(self, x, text=None):
        if text is None:
            q, k, v = self.qkv(x).chunk(3, dim=-1)
        else:
            q, k, v = self.wq(x), self.wk(text), self.wv(text)
        heads = [t.unflatten(-1, self.head_shape).transpose(1, 2) for t in (q, k, v)]
        attended = F.scaled_dot_product_attention(*heads)
        return self.dropout(self.proj(attended.transpose(1, 2).flatten(2)))


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(512, 2048)
        self.fc2 = nn.Linear(2048, 512)
        self.dropout = nn.Dropout(0.1)

    def forward(self, x):
        x = self.dropout(F.gelu(self.fc1(x)))
        return self.dropout(self.fc2(x))


class InteractionBlock(nn.Module):
    def __init__(self, num_heads, upsample=False):
        super().__init__()
        self.conv0 = nn.Conv2d(512, 512, 3, padding=1) if upsample else None
        self.norm0 = nn.LayerNorm(512)
        self.selfattn = Attention(num_heads)
        self.norm1 = nn.LayerNorm(512)
        self.attn = Attention(num_heads, cross=True)
        self.norm2 = nn.LayerNorm(512)
        self.mlp = MLP()
        self.drop_path = StochasticDepth(0.1, "row")

    def forward(self, x, text):
        if self.conv0 is not None:
            x = x.transpose(1, 2).unflatten(2, (14, 14))
            x = x + F.gelu(self.conv0(x))
            x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
            x = x.flatten(2).transpose(1, 2)
        x = x + self.drop_path(self.selfattn(self.norm0(x)))
        x = x + self.drop_path(self.attn(self.norm1(x), text))
        return x + self.drop_path(self.mlp(self.norm2(x)))


class DensityDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.convs = nn.ModuleList()
        for channels in (512, 256, 128, 64):
            conv = nn.Conv2d(channels, channels // 2, 3, padding=1)
            nn.init.xavier_normal_(conv.weight)
            self.convs.append(nn.Sequential(conv, nn.GroupNorm(8, channels // 2), nn.GELU()))
        # Preserve the spelling used by the released weights.
        self.pyradim_conv = nn.Sequential(nn.Conv2d(512, 256, 1), nn.GroupNorm(8, 256), nn.GELU())
        self.final_conv = nn.Sequential(nn.Conv2d(32, 1, 1))

    def forward(self, coarse, fine):
        x = coarse.transpose(1, 2).unflatten(2, (14, 14))
        fine = fine.transpose(1, 2).unflatten(2, (28, 28))
        for i, (conv, size) in enumerate(zip(self.convs, (28, 56, 112, 384))):
            if i == 1:
                x = x + self.pyradim_conv(fine)
            x = F.interpolate(conv(x), size=size, mode="bilinear", align_corners=False)
        return self.final_conv(x).sigmoid().squeeze(1)
