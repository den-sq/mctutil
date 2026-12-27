"""2.5D U-Net for Noise2Inverse: ``2 * ctx + 1`` neighbouring slices in, the centre slice out.

Imports PyTorch at module level; the commands import this module only after ``common.torch()`` succeeds.
"""

from __future__ import annotations

import copy

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.fusion import fuse_conv_bn_eval


ARCHITECTURE = "unet2.5d"
DEFAULT_FEATURES = (48, 96, 192, 384)
NEGATIVE_SLOPE = 0.1


def conv_block(inputs: int, outputs: int) -> nn.Sequential:
	return nn.Sequential(
		nn.Conv2d(inputs, outputs, 3, padding=1), nn.BatchNorm2d(outputs), nn.LeakyReLU(NEGATIVE_SLOPE),
		nn.Conv2d(outputs, outputs, 3, padding=1), nn.BatchNorm2d(outputs), nn.LeakyReLU(NEGATIVE_SLOPE),
	)


class UNet(nn.Module):
	"""Encoder of conv blocks with 2x max-pooling, decoder of 2x transposed convolutions and skip concatenation.

	Height and width must be multiples of ``multiple`` (2 ** (levels - 1)). The 1x1 output head runs in
	float32 even under autocast so outputs keep full precision.
	"""

	def __init__(self, in_channels: int, features=DEFAULT_FEATURES):
		super().__init__()
		features = tuple(int(width) for width in features)
		self.down = nn.ModuleList(
			[conv_block(in_channels, features[0])]
			+ [conv_block(features[k], features[k + 1]) for k in range(len(features) - 1)])
		self.up = nn.ModuleList(
			[nn.ConvTranspose2d(features[k + 1], features[k], 2, stride=2) for k in reversed(range(len(features) - 1))])
		self.merge = nn.ModuleList([conv_block(2 * features[k], features[k]) for k in reversed(range(len(features) - 1))])
		self.head = nn.Conv2d(features[0], 1, 1)
		self.multiple = 2 ** (len(features) - 1)

	def forward(self, x):
		skips = []
		for level, block in enumerate(self.down):
			x = block(x)
			if level < len(self.down) - 1:
				skips.append(x)
				x = F.max_pool2d(x, 2)
		for up, merge in zip(self.up, self.merge):
			x = merge(torch.cat([up(x), skips.pop()], 1))
		with torch.autocast(x.device.type, enabled=False):
			return self.head(x.float())


def fold_batchnorm(net: UNet) -> UNet:
	"""An inference copy of an eval-mode ``net`` with every BatchNorm folded into the convolution before it.

	The function is unchanged; each block makes two fewer passes over its activations, and LeakyReLU runs in
	place. Not for training: the folded blocks have no BatchNorm statistics to update.
	"""
	folded = copy.deepcopy(net).eval()
	for blocks in (folded.down, folded.merge):
		for index, block in enumerate(blocks):
			layers = []
			for layer in block:
				if isinstance(layer, nn.BatchNorm2d):
					layers[-1] = fuse_conv_bn_eval(layers[-1], layer)
				elif isinstance(layer, nn.LeakyReLU):
					layers.append(nn.LeakyReLU(layer.negative_slope, inplace=True))
				else:
					layers.append(layer)
			blocks[index] = nn.Sequential(*layers)
	return folded


def architecture(ctx: int, features) -> dict:
	"""Checkpoint record of the network shape."""
	return {"name": ARCHITECTURE, "in_channels": 2 * ctx + 1, "features": [int(width) for width in features],
			"out_channels": 1}


def build(arch: dict) -> UNet:
	if arch.get("name") != ARCHITECTURE:
		raise ValueError(f"unknown denoise architecture {arch.get('name')!r}")
	return UNet(arch["in_channels"], arch["features"])
