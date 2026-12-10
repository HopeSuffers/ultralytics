# ultralytics-gpu-aug

GPU training augmentation for [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) detection, packaged as a
custom trainer for **stock** Ultralytics. Not an official Ultralytics package.

The detection training augmentation (Mosaic4, RandomPerspective, MixUp, RandomHSV, RandomFlip, Format) normally runs
in the DataLoader workers on the CPU. With large images that is the bottleneck of a training. `GPUAugTrainer` runs the
same augmentation on each rank's GPU instead, one batch ahead of the trainer, and produces the same images and boxes
as the CPU pipeline of the pinned Ultralytics release (bit-exact per stage with OpenCV 4.x for identical random
draws; see `tests/README.md`).

No Ultralytics file is changed: `model.train(trainer=GPUAugTrainer)` is Ultralytics' own extension point.

## Install

```bash
pip install ./gpu_aug_plugin          # pulls ultralytics==8.4.9
```

or, without installing, put this folder first on `PYTHONPATH` (that is what `scripts/yolo-gpu` does).

Requirements: `ultralytics==8.4.9` (the release whose transforms the GPU pipeline reproduces), `torch>=2.0`; Triton
(shipped with CUDA builds of torch on Linux) for the fused kernels, otherwise a PyTorch fallback runs.

## Use

Python:

```python
from ultralytics import YOLO

from gpu_aug import GPUAugTrainer

YOLO("yolo11n.pt").train(trainer=GPUAugTrainer, data="data.yaml", imgsz=2048, batch=16, device="0,1", val_loss=False)
```

Command line (the arguments of `yolo train`; `check` runs only the pre-flight checks):

```bash
python -m gpu_aug train cfg=my-training.yaml epochs=300
python -m gpu_aug check cfg=my-training.yaml
```

`scripts/yolo-gpu` wraps the command line for a training machine: it resolves bare cfg names in a cfg folder, trains
from a fixed working directory and puts extra package folders on `PYTHONPATH`. Its header lists the environment
variables (`YOLO_GPU_PYTHON`, `YOLO_GPU_WORKDIR`, `YOLO_GPU_CFG_DIR`, `YOLO_GPU_DEPS`). Link it into `~/.local/bin`
to call it as `yolo-gpu train cfg=<file>.yaml [key=value ...]`.

### Options

Passed like training arguments (keyword arguments, `key=value`, or keys in the cfg file). The trainer removes them
before Ultralytics checks its own arguments, so stock `yolo` never sees them.

| Option | Default | Meaning |
| --- | --- | --- |
| `gpu_aug` | `True` | Accepted for cfgs that carry it; `False` is refused (use the stock trainer). |
| `val_loss` | `True` | `False` skips the validation loss during training: `val/*_loss` are logged as 0, mAP is unchanged, validation is ~14% faster. |
| `gpu_aug_decode` | `cpu` | `cpu` decodes JPEGs in the DataLoader workers with the CPU pipeline's decoder (bit-exact). `gpu` decodes with nvJPEG on the GPU (~0.5 grey levels darker than libjpeg-turbo). |

Environment: `GPU_AUG_OVERLAP=0` augments every batch serially on the training thread (debugging).

Ultralytics arguments that matter for speed: `compile: max-autotune-no-cudagraphs` was the fastest measured mode, and
`deterministic: False` is ~12% faster than Ultralytics' default `True` (keep `True` only for like-for-like A/B runs).

### Supported settings

The GPU pipeline reproduces the detection `v8_transforms` path only. The trainer refuses, before any work starts:
`task` other than `detect`, `mosaic` other than 0.0 or 1.0, `cutmix`, `flipud`, `bgr` or `multi_scale` above 0,
`rect=True`, `cache='ram'` (`'disk'` and `False` are fine), custom Albumentations transforms and torch older than 2.0.
Training images must be exactly `imgsz` x `imgsz` (the pipeline has no resize step). With `albumentations` installed
the CPU pipeline adds Blur/MedianBlur/ToGray/CLAHE at p=0.01, which the GPU pipeline does not; a warning says so.

## How it hooks into Ultralytics

`GPUAugTrainer` subclasses `ultralytics.models.yolo.detect.DetectionTrainer` and overrides only trainer hooks:

| Hook | Change |
| --- | --- |
| `build_dataset` | The training split is a `JpegBytesDataset`: the workers read images and labels and draw the MixUp partner, nothing else. Validation keeps `YOLODataset`. |
| `get_dataloader` | The stock training loader is wrapped in `GPUAugLoader`, which runs `GPUAugment` on a side CUDA stream in a producer thread, one batch ahead. |
| `preprocess_batch` | Passes the batches through: they are already normalized, channels_last and on the device. |
| `set_model_attributes` | Puts the model in channels_last, the layout of the batches. |
| `save_model` | Writes the checkpoint EMA in the default memory format, so checkpoints are ordinary Ultralytics checkpoints (`yolo val`, export and fusing work with stock Ultralytics). |
| `validate` | Skips the validation loss when `val_loss=False`. |
| `_close_dataloader_mosaic` | Also switches the GPU pipeline to its no-mosaic path. |
| `__init__` / `train` | Split off the package's options; set `PYTORCH_ALLOC_CONF=expandable_segments:True` unless an allocator config is set. |

Multi-GPU (DDP) works as with stock Ultralytics: it starts one worker per GPU that imports
`gpu_aug.trainer.GPUAugTrainer` and rebuilds it from the training arguments; `train` passes the package's options to
the workers through environment variables (`GPU_AUG`, `GPU_AUG_VAL_LOSS`, `GPU_AUG_DECODE`) while the run lasts.
Each rank augments its own batches on its own GPU with its own random stream.

## Layout

| Path | Content |
| --- | --- |
| `gpu_aug/trainer.py` | `GPUAugTrainer` and its options |
| `gpu_aug/cli.py` | `python -m gpu_aug train` / `check` and the pre-flight checks |
| `gpu_aug/loader.py` | `JpegBytesDataset` (CPU side) |
| `gpu_aug/pipeline.py` | `GPUAugment` (stage orchestration), `GPUAugLoader` (producer thread, stream handoff), `check_gpu_aug_args` |
| `gpu_aug/contract.py` | Data contract shared by the stages |
| `gpu_aug/decode.py`, `mosaic.py`, `perspective.py`, `mixup.py`, `hsv.py`, `flip_format.py` | The stages (Triton kernels with PyTorch fallbacks) |
| `scripts/yolo-gpu` | Launcher for a training machine |
| `tests/` | Parity harness against Ultralytics' CPU transforms, and unit tests (`tests/README.md`) |

## Tests

```bash
cd gpu_aug_plugin
python -m pytest tests -q                                             # synthetic data; CUDA tests skip without a GPU
GPU_AUG_DATASET=/path/to/yolo-dataset python -m pytest tests -q       # plus the real-data parity cases
GPU_AUG_IMPL=cpu_ref,gpu_geometry,gpu_photometric,gpu_decode,gpu_pipeline GPU_AUG_DATASET=... python -m pytest tests
```

## Migrating from the GPU fork

Cfgs written for the earlier fork (with `gpu_aug: True` and `val_loss: False`) run unchanged through
`python -m gpu_aug train cfg=...` or `scripts/yolo-gpu`. Two differences: the fork made `deterministic: False` the
default, stock Ultralytics defaults to `True` (set it in the cfg); and the trainer, not a cfg key, switches the GPU
augmentation on, so `yolo train` with stock Ultralytics stays the CPU path.

## License

AGPL-3.0, like Ultralytics, whose CPU transforms this package reproduces and whose trainer it extends.
