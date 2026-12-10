# ultralytics-gpu-aug, AGPL-3.0 License (extends Ultralytics YOLO, https://ultralytics.com/license)
"""Fixtures of the GPU augmentation parity suite: dataset samples, hyperparameters, implementations under test."""

from __future__ import annotations

import os

import numpy as np

os.environ.setdefault("YOLO_OFFLINE", "true")  # the suite must never reach the internet

import pytest

from . import config
from .registry import get_impl, load_plugins


def pytest_generate_tests(metafunc):
    """Parametrize every test taking ``impl_name`` over ``GPU_AUG_IMPL``."""
    if "impl_name" in metafunc.fixturenames:
        names = config.impl_names()
        metafunc.parametrize("impl_name", names, ids=names, scope="session")


@pytest.fixture(scope="session")
def hyp():
    """Reference training hyperparameters (Ultralytics defaults + the tuned run's augmentation values)."""
    return config.hyp()


@pytest.fixture(scope="session")
def imgsz() -> int:
    return config.imgsz()


@pytest.fixture(scope="session")
def device() -> str:
    return config.device()


@pytest.fixture(scope="session")
def impl(impl_name, device):
    """The implementation under test."""
    load_plugins(config.plugin_modules())
    return get_impl(impl_name, device=device)


@pytest.fixture(scope="session")
def items():
    """Raw dataset items (JPEG bytes + parsed labels); skips the dependent tests when the dataset is absent."""
    from .samples import select_items

    root = config.dataset_root()
    if root is None or not (root / config.dataset_split() / "images").is_dir():
        pytest.skip(f"dataset not found at {root} (set GPU_AUG_DATASET)")
    return select_items(root, config.dataset_split(), config.n_samples(), config.seed())


@pytest.fixture(scope="session")
def samples(items, imgsz):
    """Loaded training samples (decoded with OpenCV, resized like ``load_image``), the inputs of every stage.

    When no image without labels was found among the selected samples, the last sample is replaced by
    a copy with its labels removed: empty box arrays must flow through every stage.
    """
    import numpy as np

    loaded = [it.load_sample(imgsz) for it in items]
    if all(len(s.bboxes) for s in loaded) and len(loaded) > 1:
        last = loaded[-1]
        last.bboxes, last.cls = np.zeros((0, 4), np.float32), np.zeros((0, 1), np.float32)
        last.meta["labels_removed"] = True
    return loaded


@pytest.fixture(scope="session")
def decode_items():
    """JPEGs for the decode test (env ``GPU_AUG_DECODE_N``, default 200)."""
    import random

    from .samples import DatasetItem, list_images

    root = config.dataset_root()
    if root is None or not (root / config.dataset_split() / "images").is_dir():
        pytest.skip(f"dataset not found at {root} (set GPU_AUG_DATASET)")
    files = list_images(root, config.dataset_split())
    n = int(os.environ.get("GPU_AUG_DECODE_N", "") or 200)
    chosen = random.Random(config.seed() + 1).sample(files, k=min(n, len(files)))
    return [DatasetItem(im_file=str(f), data=f.read_bytes(), labels=np.zeros((0, 5), np.float32)) for f in chosen]


# Matched-parameter cases, built once per session and shared by every implementation under test


@pytest.fixture(scope="session")
def pipeline_n() -> int:
    """Captured end-to-end draws for the plain training variant (env ``GPU_AUG_PIPELINE_CASES``)."""
    return int(os.environ.get("GPU_AUG_PIPELINE_CASES", "") or 6)


@pytest.fixture(scope="session")
def stage_cases(decode_items, samples, hyp, imgsz, pipeline_n):
    """Lazy per-stage case builder: ``stage_cases("perspective")`` returns that stage's ``Case`` list."""
    from . import cases as c

    seed = config.seed()
    builders = {
        "decode": lambda: c.decode_cases(decode_items),
        "letterbox": lambda: c.letterbox_cases(samples, imgsz),
        "mosaic4": lambda: c.mosaic4_cases(samples, imgsz, seed),
        "perspective": lambda: c.perspective_cases(samples, hyp, imgsz, seed),
        "mixup": lambda: c.mixup_cases(samples, hyp, imgsz, seed),
        "hsv": lambda: c.hsv_cases(samples, hyp, seed),
        "flip": lambda: c.flip_cases(samples),
        "format": lambda: c.format_cases(samples, hyp, imgsz, seed),
        "pipeline": lambda: c.pipeline_cases(samples, hyp, imgsz, seed, pipeline_n),
    }
    cache = {}

    def get(stage: str):
        if stage not in cache:
            cache[stage] = builders[stage]()
        return cache[stage]

    return get
