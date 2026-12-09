# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""Strict tests of the GPU photometric stages: ``mixup``, ``hsv``, ``flip_format``.

Beyond the generic stage parity (``GPU_AUG_IMPL=gpu_photometric``), these require **bit-exact** results on inputs that
cover every case: all 2^24 colours through ``RandomHSV``, all 65,536 pixel pairs through the MixUp blend, the
flip + ``Format`` + ``collate_fn`` batch, and they count host syncs. No dataset needed; CUDA tests skip without a GPU.
"""

from __future__ import annotations

import warnings
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from ultralytics.data.gpu_augment.contract import Boxes, FlipParams

from ultralytics.data.gpu_augment import flip_format, hsv, mixup

from .params import HSVParams
from .reference import hsv_ref
from .samples import Sample

CUDA = torch.cuda.is_available()
needs_cuda = pytest.mark.skipif(not CUDA, reason="CUDA required")
DEV = "cuda:0" if CUDA else "cpu"
GAINS_HYP = (0.015, 0.7, 0.4)
U_CASES = {
    "zero": (0.0, 0.0, 0.0),
    "max": (1.0, 1.0, 1.0),
    "min": (-1.0, -1.0, -1.0),
    "mixed": (1.0, -1.0, 1.0),
    "hue_wrap": (-1.0, 0.3, -0.2),
    **{f"rand{i}": tuple(np.random.default_rng(i).uniform(-1, 1, 3)) for i in range(5)},
}


def _all_colors_bgr() -> np.ndarray:
    """4096 x 4096 BGR uint8 image holding each of the 2^24 colours exactly once."""
    i = np.arange(1 << 24, dtype=np.uint32)
    return np.stack(((i & 255), (i >> 8) & 255, (i >> 16) & 255), -1).astype(np.uint8).reshape(4096, 4096, 3)


def _to_rgb_chw(img_bgr: np.ndarray, device: str) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(img_bgr[..., ::-1].transpose(2, 0, 1))).to(device)


def _hsv_cpu_ref(img_bgr: np.ndarray, u) -> np.ndarray:
    """Ultralytics ``RandomHSV`` (OpenCV) with the unit draw ``u`` injected."""
    s = Sample(img=img_bgr.copy(), bboxes=np.zeros((0, 4), np.float32), cls=np.zeros((0, 1), np.float32))
    return hsv_ref(s, HSVParams(u=tuple(float(x) for x in u), gains_hyp=GAINS_HYP)).canonical().img


# HSV ----------------------------------------------------------------------------------------------------------------


@needs_cuda
def test_hsv_exhaustive_all_colors():
    """Every 24-bit colour, ten gain sets incl. range extremes and hue wrap: 0 mismatching values vs OpenCV."""
    img = _all_colors_bgr()
    x = _to_rgb_chw(img, DEV)[None]
    gains = torch.from_numpy(np.array([np.asarray(u) * GAINS_HYP for u in U_CASES.values()]))
    batch = x.expand(len(U_CASES), -1, -1, -1).contiguous()
    out = hsv.apply(batch, gains).cpu().numpy()
    bad = {}
    for k, (name, u) in enumerate(U_CASES.items()):
        ref = _hsv_cpu_ref(img, u)
        got = out[k].transpose(1, 2, 0)[..., ::-1]
        n = int((got != ref).sum())
        if n:
            bad[name] = n
    assert not bad, f"mismatching values per gain set: {bad}"


def test_hsv_torch_fallback_exact():
    """The pure torch fallback (CPU) is exact as well, on 2^20 random colours and three gain sets."""
    rng = np.random.default_rng(1)
    img = rng.integers(0, 256, (1024, 1024, 3), dtype=np.uint8)
    names = ("max", "min", "hue_wrap")
    x = _to_rgb_chw(img, "cpu")[None].expand(len(names), -1, -1, -1).contiguous()
    luts = hsv.hsv_luts(np.array([np.asarray(U_CASES[n]) * GAINS_HYP for n in names]))
    out = hsv.random_hsv_torch(x, luts).numpy()
    for k, n in enumerate(names):
        assert np.array_equal(out[k].transpose(1, 2, 0)[..., ::-1], _hsv_cpu_ref(img, U_CASES[n])), n


@needs_cuda
def test_hsv_device_luts_match_numpy():
    """Device-side LUTs (gains already on the GPU) equal Ultralytics' numpy LUTs, incl. hue values on the wrap."""
    rng = np.random.default_rng(2)
    u = rng.uniform(-1, 1, (2000, 3))
    edge = np.array([[k / 2.7, 0.5, -0.5] for k in (-2.7, -1, -0.5, 0, 0.5, 1, 2.7)])  # hue shift -2.7 .. 2.7
    g = np.concatenate((u, edge, np.eye(3), -np.eye(3))) * GAINS_HYP
    want = hsv.hsv_luts(g)
    got = hsv.hsv_luts(torch.from_numpy(g).to(DEV)).cpu()
    assert torch.equal(want, got)


@needs_cuda
def test_hsv_inplace_and_sample_params():
    rng = np.random.default_rng(3)
    p = hsv.sample_params(4, rng, *GAINS_HYP)
    assert p.gains.shape == (4, 3) and p.gains.dtype == torch.float64
    x = torch.randint(0, 256, (4, 3, 64, 96), dtype=torch.uint8, device=DEV)
    want = hsv.apply(x, p)
    y = x.clone()
    assert hsv.apply(y, p, inplace=True).data_ptr() == y.data_ptr()
    assert torch.equal(y, want)


# MixUp --------------------------------------------------------------------------------------------------------------


def _pair_images(device):
    """(a, b) uint8 images whose pixels enumerate all 65,536 (a, b) value pairs, all three channels."""
    a = torch.arange(256, dtype=torch.uint8).view(256, 1).expand(256, 256)
    b = torch.arange(256, dtype=torch.uint8).view(1, 256).expand(256, 256)
    return a.expand(3, -1, -1)[None].contiguous().to(device), b.expand(3, -1, -1)[None].contiguous().to(device)


@pytest.mark.parametrize("device", ["cpu"] + (["cuda:0"] if CUDA else []))
def test_mixup_exact_all_pairs(device):
    """``(a * r + b * (1 - r)).astype(uint8)`` for every (a, b) and Beta draws plus hand-picked ratios: exact."""
    a, b = _pair_images(device)
    rs = list(np.random.beta(32.0, 32.0, 24)) + [0.5, 0.25, 0.75, 1 / 3, 0.1, 0.9]
    an, bn = a[0, 0].cpu().numpy(), b[0, 0].cpu().numpy()
    for r in rs:
        want = (an * np.float64(r) + bn * (1 - np.float64(r))).astype(np.uint8)
        got = mixup.blend(a, b, [0], [r])[0]
        for c in range(3):
            assert np.array_equal(got[c].cpu().numpy(), want), f"r={r!r} channel {c}"


@needs_cuda
def test_mixup_batch_rows_and_boxes():
    """Only the owner rows are blended; partner boxes follow the main boxes with their owner remapped."""
    B, H, W = 4, 32, 48
    img = torch.randint(0, 256, (B, 3, H, W), dtype=torch.uint8, device=DEV)
    part = torch.randint(0, 256, (2, 3, H, W), dtype=torch.uint8, device=DEV)
    params = mixup.sample_params([3, 1], np.random.default_rng(0))
    boxes = _boxes([[0, 0, 4, 4], [1, 1, 5, 5], [2, 2, 6, 6]], [0, 1, 3], cls=[0, 1, 0])
    pboxes = _boxes([[10, 10, 20, 20], [11, 11, 21, 21], [12, 12, 22, 22]], [1, 0, 1], cls=[1, 1, 0])
    out, merged = mixup.apply(img, boxes, part, pboxes, params)
    assert torch.equal(out[[0, 2]], img[[0, 2]])
    for k, row in enumerate((3, 1)):
        r = float(params.r[k])
        want = (img[row].cpu().numpy() * r + part[k].cpu().numpy() * (1 - r)).astype(np.uint8)
        assert np.array_equal(out[row].cpu().numpy(), want)
    assert merged.owner.tolist() == [0, 1, 3, 1, 3, 1]
    assert merged.xyxy[3:].tolist() == pboxes.xyxy.tolist()
    assert img.data_ptr() != out.data_ptr()


# Flip + Format ------------------------------------------------------------------------------------------------------


def _boxes(xyxy, owner, cls=None, valid=None, device=DEV):
    n = len(owner)
    return Boxes(
        torch.tensor(xyxy, dtype=torch.float32, device=device).view(-1, 4),
        torch.tensor(cls if cls is not None else [0] * n, dtype=torch.float32, device=device),
        torch.tensor(owner, dtype=torch.int64, device=device),
        torch.tensor(valid if valid is not None else [True] * n, dtype=torch.bool, device=device),
    )


def _cpu_flip_format_collate(imgs_bgr, boxes_xyxy, classes, lr, ud):
    """Ultralytics ``RandomFlip(v) -> RandomFlip(h) -> Format`` per sample, then ``YOLODataset.collate_fn``."""
    from ultralytics.data.augment import Format, RandomFlip
    from ultralytics.data.dataset import YOLODataset
    from ultralytics.utils.instance import Instances

    fmt = Format(bbox_format="xywh", normalize=True, return_mask=False, return_keypoint=False, batch_idx=True, bgr=0.0)
    out = []
    for img, bx, c, l, u in zip(imgs_bgr, boxes_xyxy, classes, lr, ud):
        labels = {
            "img": img.copy(),
            "cls": np.asarray(c, np.float32).reshape(-1, 1),
            "instances": Instances(
                np.asarray(bx, np.float32).reshape(-1, 4),
                segments=np.zeros((0, 1000, 2), np.float32),  # as YOLODataset.update_labels_info for box labels
                bbox_format="xyxy",
                normalized=False,
            ),
        }
        labels = RandomFlip(direction="vertical", p=1.0 if u else 0.0)(labels)
        labels = RandomFlip(direction="horizontal", p=1.0 if l else 0.0)(labels)
        out.append(fmt(labels))
    return YOLODataset.collate_fn(out)


def _random_case(B=4, H=96, W=128, seed=0):
    rng = np.random.default_rng(seed)
    imgs = [rng.integers(0, 256, (H, W, 3), dtype=np.uint8) for _ in range(B)]
    per = [rng.integers(0, 6) for _ in range(B)]
    per[1] = 0  # an image without boxes
    boxes, classes = [], []
    for n in per:
        x1 = rng.uniform(0, W - 10, n)
        y1 = rng.uniform(0, H - 10, n)
        boxes.append(
            np.stack((x1, y1, x1 + rng.uniform(0.5, 10, n), y1 + rng.uniform(0.5, 10, n)), 1).astype(np.float32)
        )
        classes.append(rng.integers(0, 2, n).astype(np.float32))
    lr = rng.random(B) < 0.5
    ud = rng.random(B) < 0.5
    lr[0], lr[2] = True, False
    return imgs, boxes, classes, lr, ud


def _packed_interleaved(boxes, classes, seed=0):
    """Boxes of all images interleaved (per-image order kept) with invalid junk rows mixed in."""
    rng = np.random.default_rng(seed)
    queues = [list(zip(b.tolist(), c.tolist())) for b, c in zip(boxes, classes)]
    xyxy, cls, owner, valid = [], [], [], []
    while any(queues):
        i = int(rng.integers(0, len(queues)))
        if rng.random() < 0.3:  # junk: must disappear in the compaction
            xyxy.append([1, 2, 3, 4]), cls.append(7), owner.append(i), valid.append(False)
        if queues[i]:
            b, c = queues[i].pop(0)
            xyxy.append(b), cls.append(c), owner.append(i), valid.append(True)
    return _boxes(xyxy, owner, cls, valid)


@needs_cuda
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_flip_format_matches_collate(seed):
    """Batch dict equals Ultralytics flip + Format + collate + the trainer's ``/ 255``: images and boxes bit-exact."""
    imgs, boxes, classes, lr, ud = _random_case(seed=seed)
    ref = _cpu_flip_format_collate(imgs, boxes, classes, lr, ud)
    x = torch.stack([_to_rgb_chw(im, DEV) for im in imgs])
    flip = SimpleNamespace(lr=torch.from_numpy(lr), ud=torch.from_numpy(ud))  # FlipParams + ud
    got = flip_format.apply(x, _packed_interleaved(boxes, classes, seed), flip=flip)
    assert torch.equal(got["img"], ref["img"].to(DEV).float() / 255)
    assert torch.equal(got["bboxes"].cpu(), ref["bboxes"])
    assert torch.equal(got["cls"].cpu(), ref["cls"])
    assert torch.equal(got["batch_idx"].cpu(), ref["batch_idx"])
    assert got["img"].dtype == torch.float32 and got["batch_idx"].dtype == torch.float32


@needs_cuda
def test_flip_format_channels_last_and_fused_hsv():
    """channels_last output holds the same values; HSV fused into the format pass equals HSV then format."""
    imgs, boxes, classes, lr, _ = _random_case(seed=5)
    x = torch.stack([_to_rgb_chw(im, DEV) for im in imgs])
    flip = FlipParams(lr=torch.from_numpy(lr))
    gains = hsv.sample_params(len(imgs), np.random.default_rng(5), *GAINS_HYP)
    packed = _packed_interleaved(boxes, classes)
    a = flip_format.apply(hsv.apply(x, gains), packed, flip=flip)
    b = flip_format.apply(x, packed, flip=flip, hsv=gains, channels_last=True)
    assert b["img"].is_contiguous(memory_format=torch.channels_last)
    assert torch.equal(a["img"], b["img"])
    assert torch.equal(a["bboxes"], b["bboxes"])


@needs_cuda
def test_format_bgr_keeps_channel_order():
    """``swap=False`` (``Format`` with bgr draw) outputs the CPU's BGR order, i.e. reverses this RGB tensor."""
    x = torch.randint(0, 256, (2, 3, 8, 8), dtype=torch.uint8, device=DEV)
    out = flip_format.apply(x, _boxes([], []), swap=torch.tensor([False, True]))
    assert torch.equal(out["img"][0], x[0].flip(0).float() / 255)
    assert torch.equal(out["img"][1], x[1].float() / 255)
    assert out["bboxes"].shape == (0, 4) and out["cls"].shape == (0, 1) and out["batch_idx"].shape == (0,)


# Host syncs, autocast, parameters -----------------------------------------------------------------------------------


def _count_syncs(fn) -> int:
    torch.cuda.synchronize()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        torch.cuda.set_sync_debug_mode("warn")
        try:
            fn()
        finally:
            torch.cuda.set_sync_debug_mode("default")
    return sum("called a synchronizing CUDA operation" in str(x.message) for x in w)


@needs_cuda
def test_host_syncs():
    """Stages never sync with the host; flip + Format syncs exactly once (the final box compaction)."""
    B, H, W = 4, 64, 64
    x = torch.randint(0, 256, (B, 3, H, W), dtype=torch.uint8, device=DEV)
    part = torch.randint(0, 256, (1, 3, H, W), dtype=torch.uint8, device=DEV)
    rng = np.random.default_rng(0)
    g = hsv.sample_params(B, rng, *GAINS_HYP)
    mp = mixup.sample_params([2], rng)
    fp = flip_format.sample_params(B, rng)
    bx = _boxes([[1, 1, 9, 9], [2, 2, 8, 8]], [0, 2], valid=[True, False])
    pbx = _boxes([[3, 3, 7, 7]], [0])
    g_dev = g.gains.to(DEV)
    calls = {
        "hsv(host gains)": lambda: hsv.apply(x, g),
        "hsv(device gains)": lambda: hsv.apply(x, g_dev),
        "mixup": lambda: mixup.apply(x, bx, part, pbx, mp),
        "flip": lambda: flip_format.flip(x, lr=fp.lr),
    }
    for fn in calls.values():  # warm-up: kernel compilation and table caches
        fn()
    flip_format.apply(x, bx, flip=fp, hsv=g)
    counts = {k: _count_syncs(fn) for k, fn in calls.items()}
    counts["flip_format"] = _count_syncs(lambda: flip_format.apply(x, bx, flip=fp, hsv=g))
    assert counts == {**{k: 0 for k in calls}, "flip_format": 1}, counts


@needs_cuda
def test_autocast_has_no_effect():
    """Called inside the trainer's enabled autocast (as ``preprocess_batch``), results are unchanged and float32."""
    imgs, boxes, classes, lr, _ = _random_case(seed=7)
    x = torch.stack([_to_rgb_chw(im, DEV) for im in imgs])
    flip = FlipParams(lr=torch.from_numpy(lr))
    g = hsv.sample_params(len(imgs), np.random.default_rng(7), *GAINS_HYP)
    plain = flip_format.apply(x, _packed_interleaved(boxes, classes), flip=flip, hsv=g)
    with torch.autocast("cuda", enabled=True):
        amp = flip_format.apply(x, _packed_interleaved(boxes, classes), flip=flip, hsv=g)
    for k in plain:
        assert amp[k].dtype == plain[k].dtype and torch.equal(amp[k], plain[k]), k


def test_sample_params_distributions():
    """Own draws: Beta(32, 32) ratios (KS vs numpy's legacy sampler), HSV gains in range and uniform, flip rate."""
    from .compare import ks_2samp

    n = 20000
    rng = np.random.default_rng(123)
    r = mixup.sample_params(np.arange(n), rng).r.numpy()
    _, p = ks_2samp(np.random.RandomState(0).beta(32.0, 32.0, n), r)
    assert p > 1e-3 and 0 < r.min() and r.max() < 1, p
    g = hsv.sample_params(n, rng, *GAINS_HYP).gains.numpy()
    u = g / np.array(GAINS_HYP)
    assert np.abs(u).max() <= 1
    for k in range(3):
        _, p = ks_2samp(np.random.RandomState(k).uniform(-1, 1, n), u[:, k])
        assert p > 1e-3, (k, p)
    lr = flip_format.sample_params(n, rng, 0.5).lr.numpy()
    assert abs(lr.mean() - 0.5) < 3.3 * np.sqrt(0.25 / n)
    assert lr.dtype == bool
