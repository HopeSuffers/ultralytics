# GPU augmentation parity harness

Checks that a GPU implementation of the YOLO detection training augmentation reproduces Ultralytics 8.4.9's CPU
transforms (`ultralytics/data/augment.py`): per stage, end to end, and by distribution. It runs against real dataset
images with stock `ultralytics==8.4.9` installed, without internet and without installing this package.

## Run

From `gpu_aug_plugin/`:

```bash
GPU_AUG_DATASET=/path/to/yolo-dataset PYTHONPATH=$PWD python3 -m pytest tests -q
```

Without `GPU_AUG_DATASET` the synthetic-data tests run and the real-data tests skip.

| Variable | Default | Meaning |
| --- | --- | --- |
| `GPU_AUG_DATASET` | (unset) | YOLO dataset root (`<split>/images`, `<split>/labels`); tests that need it skip when it is unset or missing |
| `GPU_AUG_SPLIT` | `train` | split to draw samples from |
| `GPU_AUG_IMGSZ` | `2048` | training image size |
| `GPU_AUG_NSAMPLES` | `6` | real samples in the matched-parameter cases (one without labels when found) |
| `GPU_AUG_PIPELINE_CASES` | `6` | captured end-to-end draws (plus forced-MixUp and close_mosaic variants) |
| `GPU_AUG_DECODE_N` | `200` | JPEGs in the decode test (level 1) |
| `GPU_AUG_STAT_N` | `64` | outputs per side in the statistical tests (use 2000 for a thorough level-3 run) |
| `GPU_AUG_PARAM_N` | `10000` | parameter draws per side in `test_param_distributions` (level 2) |
| `GPU_AUG_STAT_ALPHA` | `1e-3` | KS p-value below which a feature fails |
| `GPU_AUG_SEED` | `0` | sample selection and captured draws |
| `GPU_AUG_IMPL` | `cpu_ref` | implementations under test, comma separated |
| `GPU_AUG_PLUGINS` | | extra modules to import that register implementations |
| `GPU_AUG_DEVICE` | `cuda:0` if available | device handed to implementations |
| `GPU_AUG_HYP` | | training YAML whose augmentation keys replace the reference values |
| `GPU_AUG_TOLERANCES` | | JSON overrides, e.g. `{"perspective": {"p999_abs": 30}}` |

The reference hyperparameters are those of a 2048 px detection training (see `config.REFERENCE_HYP`). The reference
environment has no `albumentations`, so its training applies no Albumentations step; the harness refuses to build the
reference pipeline where `albumentations` is installed.

## How parameters are matched

`rng_tape.py` swaps the `random` and `np.random` names inside `ultralytics.data.augment` for proxies that either
record every draw (with real seeded randomness) or replay a given list of draws. `params.py` gives each transform's
draws a type (`Mosaic4Params`, `PerspectiveParams`, `MixUpParams`, `HSVParams`, `FlipParams`, `FormatParams`, and
`PipelineParams` for one whole training sample) that decodes from and encodes to that sequence. So:

- the **CPU reference** for any parameter set is Ultralytics' unmodified transform run against a replayed tape
  (`reference.py`); nothing is re-implemented;
- `test_reference.py` proves that decoding a seeded run's draws and replaying them reproduces that run bit for bit
  (if Ultralytics changes its draw order, this fails first);
- the implementation under test receives the same typed parameters and must reproduce the reference output.

## Test modules

| Module | What it checks |
| --- | --- |
| `test_stage_parity.py` | per stage with injected draws: decode, letterbox, mosaic4, perspective, mixup, hsv, flip, format. Captured training draws plus range extremes. |
| `test_pipeline_parity.py` | one training sample end to end (`v8_transforms` + `Format`): normal draws, forced MixUp, close_mosaic phase |
| `test_statistical.py` | the implementation draws its own parameters. L2: its parameter sampler (`draw_params`) vs Ultralytics' draws, with KS tests, exact range bounds and binomial rates. Outputs: KS tests on per-output features (box count, median box size, mean box centre, channel means, std, padding fraction) and flip rates |
| `test_reference.py` | the reference and tape machinery against Ultralytics itself |
| `test_harness.py` | synthetic-data checks of conversions, tape, statistics and registry; deliberately broken implementations must fail |

What a matched comparison checks (`compare.py`): output dtype and shape; box count (for perspective cases, a box may
differ only when it sits within 0.1% of a `box_candidates` threshold, computed from the reference; elsewhere
`count_slack`, 0 by default); classes; box coordinates within `box_atol` pixels, boxes inside the image; pixel
statistics from the exact |difference| histogram (fraction equal, mean, 99.9th percentile, max, PSNR); per-channel
mean, mean |difference| and std.

Tolerances (`compare.DEFAULT_TOLERANCES`) assume that every pixel stage can be bit-exact on the GPU given identical
inputs and parameters. Level 0 is the matched-parameter pixel budget, level 1 the JPEG decode budget, level 2 the
parameter-sampler distributions and level 3 the output distributions (`test_statistical.py`):

| Stage | Budget |
| --- | --- |
| mosaic4, flip, format | exact; boxes within 1e-2 px |
| perspective, mixup, hsv (level 0) | >= 99.99 % of values equal, max abs diff <= 1, boxes within 1e-2 px, identical counts |
| pipeline | >= 99.99 % equal, mean abs diff <= 0.01, boxes within 1e-2 px (no max: HSV can amplify a rare warp +-1) |
| decode (level 1, 200 JPEGs) | per channel mean abs diff <= 1.0, abs(mean signed diff) <= 0.25, PSNR >= 40 dB |
| letterbox | loose; it is a no-op for the 2048 training images |

Implementation calls in the parity tests run inside an enabled CUDA `torch.autocast`, like `preprocess_batch` in the
trainer. An implementation must switch autocast off itself, or its fp16 box and grid math fails the box
and pixel budgets.

## Plugging in a GPU stage

Add `tests/adapters/<name>.py`. Every module in `adapters/` is imported automatically:

```python
from ..registry import StageImpl, register
from ..samples import Sample


@register("gpu")
class GpuAug(StageImpl):
    def perspective(self, samples, params):  # lists: batch them on self.device
        out = []
        for s, p in zip(samples, params):
            img, boxes, cls = my_gpu_warp(s, p.matrix(s.hw), p.out_size(s.hw), p.perspective_mode)
            out.append(Sample(img=img, bboxes=boxes, cls=cls, layout="chw", channels="rgb"))
        return out
```

Then run with `GPU_AUG_IMPL=gpu` (or `cpu_ref,gpu`). Stages the class does not override are skipped for it, so stages
can land one at a time. Inputs are canonical numpy samples from the CPU path. Return numpy or torch on any device;
set `layout`, `channels`, `bbox_format`, `normalized` on the returned `Sample` and the harness converts. `pipeline`
returns `Formatted` (CHW image as uint8 0-255 or float 0-1, normalized `xywh` boxes). For statistical tests implement
`draw_params` (your parameter sampler as `PipelineParams`), `<stage>_random` and `pipeline_random`.

The GPU stages share `gpu_aug/contract.py` (NCHW RGB uint8 images, packed `Boxes` with
`owner`/`valid`, per-stage `Params`). An adapter here is the thin bridge between that contract and these `Sample` /
`Params` objects. `PerspectiveParams.matrix()`, `HSVParams.gains` / `luts()` and `reference.draw_pipeline_params`
reproduce Ultralytics' float32 math and draw order exactly and may be reused. The method signatures and docstrings are in `registry.StageImpl`.

## Image grids for human review

```bash
GPU_AUG_DATASET=/path/to/yolo-dataset PYTHONPATH=$PWD python3 -m tests.render_grids --impl gpu --stages mosaic4,perspective,mixup,hsv,flip,pipeline
```

For each case it writes CPU | implementation | amplified difference panels with boxes (green CPU, magenta
implementation), plus full-resolution zooms around boxes, and an `index.html` listing every case with its metrics.
Output goes to `~/gpu-aug-grids/<impl>-<timestamp>` (or `--out`, `GPU_AUG_GRIDS_DIR`). The script refuses to write
inside a git work copy.
