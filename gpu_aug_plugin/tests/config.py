# ultralytics-gpu-aug, AGPL-3.0 License (extends Ultralytics YOLO, https://ultralytics.com/license)
"""Harness settings, all overridable through environment variables so the suite runs unchanged on any machine."""

from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

# Augmentation hyperparameters of the reference training run (2048 px detection training); everything else is the
# Ultralytics 8.4.9 default (ultralytics/cfg/default.yaml).
REFERENCE_HYP = {
    "hsv_h": 0.015,
    "hsv_s": 0.7,
    "hsv_v": 0.4,
    "degrees": 10.0,
    "translate": 0.1,
    "scale": 0.5,
    "shear": 2.0,
    "perspective": 0.0005,
    "flipud": 0.0,
    "fliplr": 0.5,
    "mosaic": 1.0,
    "mixup": 0.15,
    "cutmix": 0.0,
    "copy_paste": 0.0,
    "copy_paste_mode": "flip",
    "bgr": 0.0,
}


def _env(name: str, default: str) -> str:
    value = os.environ.get(name, "")
    return value if value.strip() else default


def dataset_root() -> Path | None:
    """Dataset root holding ``<split>/images`` and ``<split>/labels`` (env ``GPU_AUG_DATASET``), None when unset."""
    value = _env("GPU_AUG_DATASET", "")
    return Path(value).expanduser() if value else None


def dataset_split() -> str:
    """Dataset split to draw samples from (env ``GPU_AUG_SPLIT``, default ``train``)."""
    return _env("GPU_AUG_SPLIT", "train")


def imgsz() -> int:
    """Training image size (env ``GPU_AUG_IMGSZ``, default 2048 like the reference run)."""
    return int(_env("GPU_AUG_IMGSZ", "2048"))


def n_samples() -> int:
    """Number of real dataset samples used by the matched-parameter tests (env ``GPU_AUG_NSAMPLES``)."""
    return int(_env("GPU_AUG_NSAMPLES", "6"))


def stat_n() -> int:
    """Number of augmented outputs per side in the statistical tests (env ``GPU_AUG_STAT_N``)."""
    return int(_env("GPU_AUG_STAT_N", "64"))


def seed() -> int:
    """Base seed for sample selection and parameter draws (env ``GPU_AUG_SEED``)."""
    return int(_env("GPU_AUG_SEED", "0"))


def impl_names() -> list[str]:
    """Implementations under test, comma separated (env ``GPU_AUG_IMPL``, default ``cpu_ref``)."""
    return [x.strip() for x in _env("GPU_AUG_IMPL", "cpu_ref").split(",") if x.strip()]


def plugin_modules() -> list[str]:
    """Extra modules imported to register adapters (env ``GPU_AUG_PLUGINS``, comma separated)."""
    return [x.strip() for x in _env("GPU_AUG_PLUGINS", "").split(",") if x.strip()]


def device() -> str:
    """Torch device handed to implementations (env ``GPU_AUG_DEVICE``, default ``cuda:0`` when available)."""
    explicit = os.environ.get("GPU_AUG_DEVICE", "").strip()
    if explicit:
        return explicit
    import torch

    return "cuda:0" if torch.cuda.is_available() else "cpu"


def hyp(**overrides) -> SimpleNamespace:
    """Return the full hyperparameter namespace: Ultralytics defaults, reference overrides, optional YAML, kwargs.

    ``GPU_AUG_HYP`` may point to a training YAML (for example the reference run's config); its augmentation keys then
    replace ``REFERENCE_HYP``.
    """
    from ultralytics.utils import DEFAULT_CFG_DICT

    values = dict(DEFAULT_CFG_DICT)
    values.update(REFERENCE_HYP)
    yaml_path = os.environ.get("GPU_AUG_HYP", "").strip()
    if yaml_path:
        from ultralytics.utils import YAML

        loaded = YAML.load(yaml_path)
        values.update({k: v for k, v in loaded.items() if k in REFERENCE_HYP})
    values.update(overrides)
    return SimpleNamespace(**values)


def grids_dir() -> Path:
    """Default output folder of ``render_grids.py`` (env ``GPU_AUG_GRIDS_DIR``), outside any git work copy."""
    return Path(_env("GPU_AUG_GRIDS_DIR", str(Path.home() / "gpu-aug-grids"))).expanduser()
