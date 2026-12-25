# mctutil denoise

Self-supervised denoising of reconstructed slice stacks with Noise2Inverse
(Hendriksen, Pelt and Batenburg, *IEEE Trans. Comput. Imaging* 6, 2020).

Run `mctutil denoise --help` to list commands and
`mctutil denoise <task> --help` for a command's options.

## Commands

- **`n2i-train`** — Train a 2.5D U-Net on two reconstructions of the same
  volume: one from the even projection angles (`--even`) and one from the odd
  angles (`--odd`). Their noise is independent while the signal is shared, so a
  network that predicts the odd slice from even slices (and the reverse)
  converges to the noise-free slice. Writes one checkpoint (`--out MODEL.pt`).
- **`n2i-apply`** — Denoise a slice stack with a checkpoint, writing one
  uncompressed TIFF per input slice under the same filename, as `float32` in
  input units or as `uint16` through a fixed `--window LO,HI`.

## Workflow

```bash
# Reconstruct the same rows twice, from projections 0, 2, 4, ... and 1, 3, 5, ...
mctutil denoise n2i-train --even rec_even/ --odd rec_odd/ --out n2i_ctx1.pt \
  --crop 3600,8000,1200,11600 --z-range 40:104
mctutil denoise n2i-apply --model n2i_ctx1.pt --input rec_full/ --output rec_n2i/
mctutil denoise n2i-apply --model n2i_ctx1.pt --input rec_full/ --output rec_n2i_u16/ \
  --dtype uint16 --window -0.002,0.01
```

The network can be applied to the full-angle reconstruction (as above) or to
each split, averaging the two results. Inputs to `n2i-apply` must be in the same
units as the training splits; the checkpoint carries the training scale.

## Inputs

All stacks use the shared slice discovery: immediate `.tif` / `.tiff` files in
natural order, rejecting ambiguous names. `--even` and `--odd` must be different
directories listing the same filenames, with slices of one shape (the same
stack twice would carry identical noise in input and target, and the network
would learn the identity). `--z-range A:B` selects positions `A` to `B - 1` of that listing
(either end may be omitted) and `--crop Y0,Y1,X0,X1` a region of every slice.
Non-finite input values are replaced by 0 and counted in a warning.

## Training

- Both splits of the selected slices and region are divided by one global
  scale, the standard deviation of the central half (in y and x) of the middle
  selected slice of both splits, and held on the device as float16. Plan for
  `4 * slices * height * width` bytes of device memory, plus the network.
- Input channels are the target slice and `--ctx` neighbours on each side.
  The last `--val-slices` slices are held out; `ctx` slices at the edges of the
  training and validation parts are never targets, so no training input is a
  validation input.
- Each iteration draws `--batch` random `--patch` squares with random
  direction (even -> odd or odd -> even) and random vertical / horizontal flips.
- U-Net channels `--features` (default 48, 96, 192, 384) per level, with
  BatchNorm, LeakyReLU(0.1), max-pool down and transposed-convolution up;
  `--patch` must be a multiple of `2 ** (levels - 1)`.
- AdamW (weight decay 1e-4) with a OneCycle schedule peaking at `--lr` after 5%
  of `--iters` (two steps for `--iters 20`, where 5% would be the single step
  that `OneCycleLR` cannot schedule), MSE loss, bf16 autocast on GPUs that support it (float32
  otherwise). The output head always runs in float32.
- Every `--val-every` iterations, the mean training loss and the loss on fixed
  validation patches are logged. The log starts with the untrained validation
  loss, so a falling curve shows learning; the floor is the noise variance of
  the target split (in scaled units).
- The same `--seed` (0 to 2**32 - 1) on the same device and data reproduces the
  weights. The checkpoint's directory is created and checked for writability
  before the data are loaded, so a bad `--out` fails at once.

## Checkpoint

`MODEL.pt` is a `torch.save` dictionary readable with `torch.load(...,
weights_only=True)`:

| Key | Meaning |
|---|---|
| `format`, `version` | `"mctutil.denoise.n2i"`, `1` |
| `arch` | `{"name": "unet2.5d", "in_channels", "features", "out_channels"}` |
| `ctx`, `scale` | context slices per side; divisor applied to inputs and multiplied back on outputs |
| `state_dict` | network weights (CPU tensors) |
| `train_log` | `[{"iter", "train_loss", "val_loss", "lr", "seconds"}, ...]` |
| `params` | input paths, `z_range`, `crop`, slice shape, and the training options |

## Inference

`n2i-apply` streams the stack: it keeps a rolling buffer of `2 * ctx + 1` scaled
float16 slices on the device (the first and last slice of the whole stack stand
in for neighbours past its ends), reads the next slice and writes the previous
one on background threads, and denoises each slice in tiles. Tiles are `--tile`
pixels square and start at multiples of the network's pooling factor
(`2 ** (levels - 1)`, 8 for the default four levels), so every tile pools on the
same grid as the whole slice; the last tile of a row or column starts at the
last such multiple that leaves room for a full tile and reads on to the slice
edge (at most 7 px more). Each tile writes only the part that keeps at least
`--overlap` pixels of context to every interior side. An output pixel depends on
`7 * 2 ** (levels - 1) - 5` pixels on each side (51 for four levels), so with
`--overlap` at least that (the default 64 covers four levels) tiled output
equals a whole-slice pass up to floating-point rounding of the convolution
kernels; a smaller overlap is accepted with a warning. With `--z-range`, only
those positions are written, but neighbours outside the range are still read.

For inference the network's BatchNorm layers are folded into the convolutions
before them (same function, fewer passes over the activations). On CUDA, tiles
run under fp16 autocast (training keeps bf16) and the network is compiled with
`torch.compile` on the first tile. fp16 runs at the bf16 rate on tensor cores
and lands much closer to a float32 pass: on an AAA588 slice the median
difference from float32 was 2.7 uint16 steps of the display window, against 24
for bf16. A tile whose fp16 prediction is not finite is redone in float32 and
logged. Compilation needs a C compiler (e.g. `build-essential`) for Triton; if
it fails, a warning is logged and the uncompiled network is used.

Measured on 11632 x 11632 float32 slices with the default network, `--ctx 1`,
`--tile 2048` on an RTX A6000: 2.5 GiB peak allocated GPU memory; 3.4 s of GPU
time per slice with bf16 and no folding, 2.9 s folded with fp16, and 2.5 s
compiled (about 15 s of one-time compilation per run). Larger tiles were not
faster (4096: 3.1 s folded, bf16). Lower `--tile` if a GPU runs out of memory.

With `--strips` each tile spans the slice's full width and `--tile` sets its height. That computes fewer pixels twice
where tiles overlap. On 11632-px slices, six 2048-row strips compute 143 M pixels against 151 M for 36 square tiles.
- **Speed:** about 7% faster on an RTX A6000: 2.085 s a slice against 2.22–2.25 s, alternating runs of AAA588 slices
  2152–2167.
- **Memory:** 11.9 GiB peak GPU memory against 2.5 GiB.
- **Output:** strips and square tiles differ only by the fp16 rounding of the convolution kernels. 3% of uint16
  values change, median 0, max 21 steps, and both are a median 2 steps from a float32 pass.

`--dtype uint16` maps `round(clip((v - LO) / (HI - LO), 0, 1) * 65535)`, so LO
becomes 0 and HI 65535. Outputs are written atomically (a hidden `.part` file
renamed into place); existing outputs are kept unless `--overwrite` is given, so
an interrupted run resumes. The output directory records the model's SHA-256,
the input directory, `--dtype` and `--window` in `.n2i-apply.json` before the
first slice is written; a later run with different values, or one that would
keep slices in a directory without that record, stops instead of mixing
results. `--overwrite` rewrites the selected slices and replaces the record
(slices outside its `--z-range` are left as they are).

## Dependencies

The `denoise` extra provides `tifffile`. PyTorch is required as well but is not
declared in the package metadata, because its build must match the machine's
CUDA driver: install a suitable `torch` into the runtime environment (a CPU
build also works, slowly). Without it, the commands stop with an explanation;
`--help` and `n2i-train --dry-run` work without it.
