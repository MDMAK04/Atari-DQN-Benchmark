import torch
import torch.nn as nn


class NatureCNN(nn.Module):
    def __init__(self, n_actions):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(4, 32, kernel_size=8, stride=4), nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2), nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1), nn.ReLU(),
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 512), nn.ReLU(),
            nn.Linear(512, n_actions),
        )

    def forward(self, x):
        return self.net(x / 255.0)


class ResBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.ReLU(),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
        )

    def forward(self, x):
        return x + self.block(x)


class DuelingResNet(nn.Module):
    def __init__(self, n_actions):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(4, 32, kernel_size=8, stride=4),
            ResBlock(32),
            nn.Conv2d(32, 64, kernel_size=4, stride=2),
            ResBlock(64),
            nn.ReLU(),
            nn.Flatten(),
        )
        feat_dim = 64 * 9 * 9
        self.value_stream = nn.Sequential(
            nn.Linear(feat_dim, 256), nn.ReLU(), nn.Linear(256, 1)
        )
        self.adv_stream = nn.Sequential(
            nn.Linear(feat_dim, 256), nn.ReLU(), nn.Linear(256, n_actions)
        )

    def forward(self, x):
        f = self.conv(x / 255.0)
        v = self.value_stream(f)
        a = self.adv_stream(f)
        return v + (a - a.mean(dim=1, keepdim=True))


class AtariViT(nn.Module):
    def __init__(self, n_actions, patch_size=12, embed_dim=128, depth=2, num_heads=4):
        super().__init__()
        num_patches = (84 // patch_size) ** 2
        self.patch_embed = nn.Conv2d(4, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.pos_embed = nn.Parameter(torch.randn(1, num_patches, embed_dim) * 0.02)

        self.layers = nn.ModuleList([
            nn.ModuleDict({
                "norm1": nn.LayerNorm(embed_dim),
                "attn": nn.MultiheadAttention(embed_dim, num_heads, batch_first=True),
                "norm2": nn.LayerNorm(embed_dim),
                "mlp": nn.Sequential(
                    nn.Linear(embed_dim, embed_dim * 2),
                    nn.GELU(),
                    nn.Linear(embed_dim * 2, embed_dim),
                ),
            })
            for _ in range(depth)
        ])

        self.head = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, 256),
            nn.GELU(),
            nn.Linear(256, n_actions),
        )

    def forward(self, x, return_attn=False):
        x = x / 255.0
        x = self.patch_embed(x).flatten(2).transpose(1, 2) + self.pos_embed
        attn_weights = None
        for layer in self.layers:
            h = layer["norm1"](x)
            attn_out, attn_weights = layer["attn"](h, h, h, need_weights=return_attn)
            x = x + attn_out
            x = x + layer["mlp"](layer["norm2"](x))
        q_values = self.head(x.mean(dim=1))
        return (q_values, attn_weights) if return_attn else q_values