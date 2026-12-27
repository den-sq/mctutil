"""Learned denoising command group."""

from mctutil.lazy import LazyGroup


main = LazyGroup(
	name="denoise",
	help="Self-supervised denoising of reconstructed slice stacks (Noise2Inverse).",
	lazy_subcommands={
		"n2i-train": "mctutil.denoise.n2i_train:n2i_train",
		"n2i-apply": "mctutil.denoise.n2i_apply:n2i_apply",
	},
)
