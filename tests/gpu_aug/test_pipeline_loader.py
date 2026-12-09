# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""Trainer integration: ``GPUAugLoader`` producer thread / stream handoff, the ``gpu_aug`` flag and its argument guard.

The end-to-end augmentation parity of ``GPUAugment`` runs through the harness as implementation ``gpu_pipeline``
(``GPU_AUG_IMPL=gpu_pipeline``, ``adapters/gpu_pipeline.py``).
"""

from __future__ import annotations

import threading
from types import SimpleNamespace

import pytest
import torch

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


class _FakeLoader:
    """Stands in for the InfiniteDataLoader of raw batches: ``len`` batches per ``iter``, ``reset``, ``dataset``."""

    def __init__(self, n: int):
        self.n, self.dataset, self.num_workers, self.resets, self.start = n, "ds", 3, 0, 0

    def __len__(self):
        return self.n

    def __iter__(self):  # like InfiniteDataLoader: one persistent stream, len(self) items per iter()
        for _ in range(self.n):
            self.start += 1
            yield {"i": self.start - 1}

    def reset(self):
        self.resets += 1


class _SlowAug:
    """Produces ``img`` = batch index after enough GPU work that an unsynchronized consumer would read garbage."""

    def __init__(self, device, fail_at: int | None = None):
        self.device = torch.device(device)
        self.fail_at = fail_at
        self.threads = set()

    def __call__(self, raw):
        self.threads.add(threading.get_ident())
        if raw["i"] == self.fail_at:
            raise RuntimeError("boom")
        x = torch.zeros((1024, 1024), device=self.device)
        for _ in range(20):  # keep the side stream busy for a while
            x = torch.sin(x) * 0.0
        return {"img": x + float(raw["i"]), "i": raw["i"]}


def _wrap(loader, aug, **kw):
    from ultralytics.data.gpu_augment.pipeline import GPUAugLoader

    return GPUAugLoader(loader, aug, **kw)


@cuda
@pytest.mark.parametrize("overlap", [True, False])
def test_loader_yields_every_batch_in_order_with_ready_tensors(overlap):
    aug = _SlowAug("cuda:0")
    gl = _wrap(_FakeLoader(12), aug, overlap=overlap)
    for epoch in range(2):
        seen = []
        for b in gl:
            # consumer stream waited on the producer's event: the values are final without any extra sync
            seen.append((b["i"], float(b["img"].mean())))
        assert [s[0] for s in seen] == list(range(12 * epoch, 12 * (epoch + 1)))
        assert all(abs(v - i) < 1e-6 for i, v in seen)
    if overlap:
        assert len(aug.threads) == 2, "first batch on the caller, the rest on the producer thread"
    assert gl._producer is None
    assert gl.stats["batches"] == 24
    assert all(gl.stats[k] >= 0 for k in ("loader_wait_s", "produce_s", "queue_full_s", "consumer_wait_s"))


@cuda
def test_loader_forwards_attributes_and_reset():
    fl = _FakeLoader(3)
    gl = _wrap(fl, _SlowAug("cuda:0"))
    assert len(gl) == 3 and gl.dataset == "ds" and gl.num_workers == 3
    gl.reset()
    assert fl.resets == 1


@cuda
def test_loader_propagates_producer_errors():
    gl = _wrap(_FakeLoader(6), _SlowAug("cuda:0", fail_at=3))
    got = []
    with pytest.raises(RuntimeError, match="boom"):
        for b in gl:
            got.append(b["i"])
    assert got == [0, 1, 2]
    assert gl._producer is None


@cuda
def test_loader_early_break_stops_the_producer():
    gl = _wrap(_FakeLoader(50), _SlowAug("cuda:0"))
    it = iter(gl)
    next(it)
    next(it)
    producer = gl._producer
    assert producer is not None and producer.thread.is_alive()
    it.close()  # what garbage collection does when the trainer breaks out of the epoch
    assert gl._producer is None and not producer.thread.is_alive()


def _args(**kw):
    base = dict(task="detect", mosaic=1.0, cutmix=0.0, flipud=0.0, bgr=0.0, multi_scale=0.0, rect=False,
                augmentations=None)
    base.update(kw)
    return SimpleNamespace(**base)


def test_check_args_accepts_reference_and_refuses_unsupported():
    from ultralytics.data.gpu_augment import check_gpu_aug_args

    check_gpu_aug_args(_args())
    check_gpu_aug_args(_args(mosaic=0.0))
    for bad in (dict(mosaic=0.5), dict(cutmix=0.1), dict(flipud=0.5), dict(bgr=0.1), dict(multi_scale=0.5),
                dict(rect=True), dict(task="segment"), dict(augmentations=["x"])):
        with pytest.raises(ValueError, match="gpu_aug=True does not support"):
            check_gpu_aug_args(_args(**bad))


def test_gpu_aug_flag_is_a_bool_cfg_key():
    from ultralytics.cfg import CFG_BOOL_KEYS, get_cfg
    from ultralytics.utils import DEFAULT_CFG_DICT

    assert DEFAULT_CFG_DICT["gpu_aug"] is False
    assert "gpu_aug" in CFG_BOOL_KEYS
    assert get_cfg(overrides={"gpu_aug": True}).gpu_aug is True
    with pytest.raises(TypeError):
        get_cfg(overrides={"gpu_aug": 1.5})


def test_val_loss_flag_defaults_on_and_is_a_bool_cfg_key():
    from ultralytics.cfg import CFG_BOOL_KEYS, get_cfg
    from ultralytics.utils import DEFAULT_CFG_DICT

    assert DEFAULT_CFG_DICT["val_loss"] is True  # stock behaviour unless switched off
    assert "val_loss" in CFG_BOOL_KEYS
    assert get_cfg(overrides={"val_loss": False}).val_loss is False
    with pytest.raises(TypeError):
        get_cfg(overrides={"val_loss": 0.5})
