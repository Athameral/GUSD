"""Compact Gaussian-feature projection and voxel semantic decoder.

The caller supplies only selected voxel rows; this module never constructs a
volume. Coordinates are normalized to the scene range before encoding.
"""
import torch
from torch import nn


class ResidualBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(width, width), nn.ReLU(inplace=False),
                                 nn.Linear(width, width))

    def forward(self, x):
        return x + self.net(x)


class GNFSemanticDecoder(nn.Module):
    def __init__(self, input_dim, num_classes, feature_dim=32,
                 projection_hidden=128, hidden_dim=128, num_blocks=5):
        super().__init__()
        if feature_dim not in (16, 32, 64):
            raise ValueError('feature_dim must be 16, 32, or 64')
        self.feature_dim = feature_dim
        self.projection = nn.Sequential(nn.Linear(input_dim, projection_hidden),
                                        nn.ReLU(inplace=False),
                                        nn.Linear(projection_hidden, feature_dim))
        self.input_layer = nn.Linear(feature_dim + 39, hidden_dim)
        self.blocks = nn.Sequential(*(ResidualBlock(hidden_dim) for _ in range(num_blocks)))
        self.output_layer = nn.Linear(hidden_dim, num_classes)

    def project(self, gaussian_features):
        return self.projection(gaussian_features)

    def forward(self, voxel_features, normalized_xyz):
        if voxel_features.ndim != 2 or voxel_features.shape[1] != self.feature_dim:
            raise ValueError('voxel_features must have shape [N, feature_dim]')
        if normalized_xyz.shape != (voxel_features.shape[0], 3):
            raise ValueError('normalized_xyz must have shape [N, 3]')
        frequencies = 2.0 ** torch.arange(6, device=normalized_xyz.device,
                                          dtype=normalized_xyz.dtype)
        phase = normalized_xyz.unsqueeze(-1) * frequencies
        encoding = torch.cat((normalized_xyz, phase.sin().flatten(1),
                              phase.cos().flatten(1)), dim=-1)
        x = torch.cat((voxel_features, encoding), dim=-1)
        return self.output_layer(self.blocks(self.input_layer(x).relu()))
