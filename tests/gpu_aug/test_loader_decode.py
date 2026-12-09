# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""Byte loader, JPEG decode and the mosaic ring buffer of ``ultralytics.data.gpu_augment``.

- ``JpegBytesDataset`` yields the same files, labels and shapes as ``YOLODataset`` for the same indices, and the MixUp
  partner draw has Ultralytics' rate and uniform partner choice (``close_mosaic`` turns it off).
- ``decode_cpu`` (the worker fallback) is bit-identical to ``load_image``; nvJPEG is checked against the level-1
  budget here and through the harness (``GPU_AUG_IMPL=gpu_decode``), and stays correct when called from a producer thread
  on a side stream right after the stream freed memory that queued kernels still write.
- ``RingBuffer`` holds exactly the indices of Ultralytics' ``dataset.buffer`` after every load (the real
  ``BaseDataset.load_image`` is the reference), and its partner draws match ``Mosaic.get_indexes`` in distribution.

Real-data tests build a small dataset of symlinks in a temporary folder, so ``labels.cache`` is never written next to
the shared dataset.
"""

from __future__ import annotations

import math
import random
import threading
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

from ultralytics.data.dataset import YOLODataset
from ultralytics.data.gpu_augment.decode import (
    NVJPEG_TOLERANCE,
    RingBuffer,
    decode,
    decode_cpu,
    decode_list,
    resized_hw,
    split_labels,
)
from ultralytics.data.gpu_augment.loader import JpegBytesDataset

from . import config
from .compare import ks_2samp

CUDA = torch.cuda.is_available()
needs_cuda = pytest.mark.skipif(not CUDA, reason="CUDA not available")


def _hyp(**kw):
    return config.hyp(**kw)


def _ds(cls, root: Path, hyp, augment=True, imgsz=None, batch=8, **kw):
    return cls(
        img_path=str(root / "images"),
        imgsz=imgsz or config.imgsz(),
        batch_size=batch,
        augment=augment,
        hyp=hyp,
        rect=False,
        cache=None,
        single_cls=False,
        stride=32,
        pad=0.0,
        prefix="",
        task="detect",
        classes=None,
        data={"names": {0: "a", 1: "b"}, "channels": 3},
        **kw,
    )


def _synthetic_dataset(root: Path, n: int, sizes=((96, 128), (128, 96), (128, 128))) -> Path:
    """Tiny JPEG dataset with random boxes; several shapes so ``load_image`` resizes."""
    (root / "images").mkdir(parents=True)
    (root / "labels").mkdir()
    rng = np.random.default_rng(0)
    for i in range(n):
        h, w = sizes[i % len(sizes)]
        img = rng.integers(0, 255, (h, w, 3), dtype=np.uint8)
        cv2.imwrite(str(root / "images" / f"im{i:04d}.jpg"), img)
        k = int(rng.integers(1, 5))
        lines = [
            f"{rng.integers(0, 2)} {x:.5f} {y:.5f} {bw:.5f} {bh:.5f}" for x, y, bw, bh in rng.uniform(0.2, 0.4, (k, 4))
        ]
        (root / "labels" / f"im{i:04d}.txt").write_text("\n".join(lines) + "\n")
    return root


@pytest.fixture(scope="module")
def syn_root(tmp_path_factory):
    return _synthetic_dataset(tmp_path_factory.mktemp("syn"), 100)


@pytest.fixture(scope="module")
def real_root(tmp_path_factory):
    """Symlinks to ``GPU_AUG_NSAMPLES * 8`` real train images and their labels in a temporary dataset."""
    root = config.dataset_root()
    src = root / config.dataset_split() if root is not None else None
    if src is None or not (src / "images").is_dir():
        pytest.skip(f"dataset not found at {src}")
    from .samples import list_images

    files = random.Random(config.seed() + 5).sample(list_images(config.dataset_root(), config.dataset_split()), 48)
    root = tmp_path_factory.mktemp("real")
    (root / "images").mkdir()
    (root / "labels").mkdir()
    for f in files:
        (root / "images" / f.name).symlink_to(f)
        lb = src / "labels" / f.with_suffix(".txt").name
        if lb.exists():
            (root / "labels" / lb.name).symlink_to(lb)
    return root


# Loader ---------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("which", ["syn", "real"])
def test_loader_matches_yolodataset(which, request):
    """Same indices give the same file, labels, shapes, and (decoded) image as ``YOLODataset.get_image_and_label``."""
    root = request.getfixturevalue(f"{which}_root")
    imgsz = 112 if which == "syn" else config.imgsz()
    ref = _ds(YOLODataset, root, _hyp(), imgsz=imgsz)
    gpu = _ds(JpegBytesDataset, root, _hyp(mixup=0.0), imgsz=imgsz)
    cpu = _ds(JpegBytesDataset, root, _hyp(mixup=0.0), imgsz=imgsz, decode="cpu")
    assert len(gpu) == len(ref) == len(cpu) and gpu.im_files == ref.im_files
    for i in range(len(ref)):
        r = ref.get_image_and_label(i)
        g, c = gpu[i], cpu[i]
        assert g["im_file"] == c["im_file"] == r["im_file"]
        assert g["index"] == i and g["mix"] is None
        inst = r["instances"]
        assert inst.normalized and inst._bboxes.format == "xywh"
        np.testing.assert_array_equal(g["raw_bboxes"].numpy(), inst.bboxes)
        np.testing.assert_array_equal(g["raw_cls"].numpy(), r["cls"])
        assert g["raw_cls"].dtype == g["raw_bboxes"].dtype == torch.float32
        assert tuple(g["ori_shape"]) == tuple(r["ori_shape"]) and tuple(g["resized_shape"]) == tuple(r["resized_shape"])
        bgr = r["img"]
        assert g["jpeg"].ndim == 1 and bytes(g["jpeg"].numpy()) == Path(r["im_file"]).read_bytes()
        rgb = bgr[..., ::-1].transpose(2, 0, 1)
        np.testing.assert_array_equal(c["jpeg"].numpy(), rgb)  # worker cv2 decode (+ resize) is exact
        np.testing.assert_array_equal(decode_cpu(g["jpeg"], imgsz).numpy(), rgb)


def test_collate(syn_root):
    ds = _ds(JpegBytesDataset, syn_root, _hyp(mixup=1.0), imgsz=112)
    random.seed(3)
    items = [ds[i] for i in (5, 0, 17, 42)]
    items[2]["mix"] = None  # a sample without partner in the middle
    b = JpegBytesDataset.collate_fn(items)
    n = [len(it["raw_cls"]) for it in items]
    assert len(b["jpeg"]) == 4 and b["decoded"] is False
    assert b["raw_cls"].shape == (sum(n), 1) and b["raw_bboxes"].shape == (sum(n), 4)
    assert b["raw_batch_idx"].tolist() == [k for k, c in enumerate(n) for _ in range(c)]
    assert b["index"].tolist() == [5, 0, 17, 42]
    assert b["mix_owner"].tolist() == [0, 1, 3]
    mixes = [items[k]["mix"] for k in (0, 1, 3)]
    assert b["mix_index"].tolist() == [m["index"] for m in mixes]
    nm = [len(m["raw_cls"]) for m in mixes]
    assert b["mix_batch_idx"].tolist() == [k for k, c in enumerate(nm) for _ in range(c)]
    torch.testing.assert_close(b["mix_bboxes"], torch.cat([m["raw_bboxes"] for m in mixes]))
    bb, cc = split_labels(b["raw_cls"], b["raw_bboxes"], b["raw_batch_idx"], 4)
    for k, it in enumerate(items):
        assert torch.equal(bb[k], it["raw_bboxes"]) and torch.equal(cc[k], it["raw_cls"])
    nomix = JpegBytesDataset.collate_fn([dict(it, mix=None) for it in items])
    assert nomix["mix_jpeg"] == [] and nomix["mix_owner"].shape == (0,) and nomix["mix_bboxes"].shape == (0, 4)


def test_mixup_draws(syn_root):
    """MixUp rate = hyp.mixup within 4 binomial SE, partner uniform over the dataset, off after close_mosaic."""
    ds = _ds(JpegBytesDataset, syn_root, _hyp(), imgsz=112)
    ds._read = lambda i: {"index": i}  # draws only: skip file reads
    ds.labels = [dict(lb, shape=(1, 1)) for lb in ds.labels]
    random.seed(0)
    n, p = 20000, ds.mixup
    assert p == pytest.approx(0.15)
    partners = [m["index"] for m in (ds[i % len(ds)]["mix"] for i in range(n)) if m is not None]
    rate, se = len(partners) / n, math.sqrt(p * (1 - p) / n)
    assert abs(rate - p) < 4 * se, (rate, p, se)
    counts = np.bincount(partners, minlength=len(ds))
    exp = len(partners) / len(ds)
    chi2 = float(((counts - exp) ** 2 / exp).sum())
    dof = len(ds) - 1
    assert abs(chi2 - dof) < 5 * math.sqrt(2 * dof), chi2  # chi-square ~ N(dof, 2 dof)
    ds.close_mosaic(hyp=_hyp())
    assert ds.mixup == 0.0 and all(ds[i % len(ds)]["mix"] is None for i in range(2000))
    val = _ds(JpegBytesDataset, syn_root, _hyp(), imgsz=112, augment=False)
    assert val.mixup == 0.0


def test_dataloader_workers(syn_root):
    """Through the real ``build_dataloader`` (workers seeded by ``seed_worker``), both decode modes."""
    from ultralytics.data.build import build_dataloader

    for mode in ("gpu", "cpu"):
        ds = _ds(JpegBytesDataset, syn_root, _hyp(mixup=0.5), imgsz=112, decode=mode)
        dl = build_dataloader(ds, batch=8, workers=2, shuffle=True, rank=-1)
        it = iter(dl)
        batches = [next(it) for _ in range(5)]
        for b in batches:
            assert len(b["jpeg"]) == 8 and b["decoded"] == (mode == "cpu")
            imgs = decode_list(b["jpeg"] + b["mix_jpeg"], "cpu", imgsz=112, backend="cpu")
            for img, rs in zip(imgs, b["resized_shape"]):
                assert tuple(img.shape) == (3, *rs)
            assert all(img.shape[0] == 3 and max(img.shape[1:]) == 112 for img in imgs)
        assert sum(len(b["mix_jpeg"]) for b in batches) > 0
        del it, dl


# Decode ---------------------------------------------------------------------------------------------------------------


def test_decode_cpu_resize_exact(syn_root):
    """The worker fallback resizes exactly like ``load_image`` (INTER_LINEAR to ``resized_hw``)."""
    from ultralytics.utils.patches import imread

    for f in sorted((syn_root / "images").iterdir())[:3]:
        im = imread(str(f))
        h, w = resized_hw(*im.shape[:2], 200)
        ref = cv2.resize(im, (w, h), interpolation=cv2.INTER_LINEAR)[..., ::-1].transpose(2, 0, 1)
        np.testing.assert_array_equal(decode_cpu(f.read_bytes(), 200).numpy(), ref)


def test_decode_cpu_fast_path_exact(decode_items):
    """The worker fast path (torchvision CPU decoder) returns exactly ``cv2.imdecode``'s values, RGB CHW."""
    for it in decode_items[:50]:
        ref = cv2.imdecode(np.frombuffer(it.data, np.uint8), cv2.IMREAD_COLOR)[..., ::-1].transpose(2, 0, 1)
        fast, slow = decode_cpu(it.data, config.imgsz()), decode_cpu(it.data, config.imgsz(), fast=False)
        assert slow.is_contiguous() and decode_list([fast], "cpu")[0].is_contiguous()
        np.testing.assert_array_equal(fast.numpy(), ref, err_msg=it.im_file)
        np.testing.assert_array_equal(slow.numpy(), ref, err_msg=it.im_file)


def _decode_stats(ref_rgb: np.ndarray, out_rgb: np.ndarray) -> dict:
    d = out_rgb.astype(np.int16) - ref_rgb.astype(np.int16)
    mse = float((d.astype(np.float64) ** 2).mean())
    return {
        "mean_abs": np.abs(d).mean((1, 2)),
        "mean": d.mean((1, 2)),
        "max": int(np.abs(d).max()),
        "psnr": 99.0 if mse == 0 else 10 * math.log10(255**2 / mse),
    }


@needs_cuda
def test_nvjpeg_documented_tolerance(decode_items, device):
    """nvJPEG vs cv2 on ``GPU_AUG_DECODE_N`` JPEGs within ``NVJPEG_TOLERANCE`` (measured; see ``decode.py``).

    The level-1 budget (|mean signed diff| <= 0.25) is not met by nvJPEG: it rounds down where libjpeg-turbo
    rounds. The share of images meeting it is printed; the exact ``cpu`` backend meets it (``test_stage_parity``).
    """
    tol = NVJPEG_TOLERANCE
    worst = {"mean_abs": 0.0, "mean": 0.0, "max": 0, "psnr": 99.0}
    spec_ok = 0
    for i in range(0, len(decode_items), 16):
        chunk = decode_items[i : i + 16]
        outs = decode_list([torch.frombuffer(bytearray(it.data), dtype=torch.uint8) for it in chunk], device)
        for it, o in zip(chunk, outs):
            ref = cv2.imdecode(np.frombuffer(it.data, np.uint8), cv2.IMREAD_COLOR)[..., ::-1].transpose(2, 0, 1)
            s = _decode_stats(ref, o.cpu().numpy())
            assert o.dtype == torch.uint8 and o.is_contiguous() and tuple(o.shape) == ref.shape
            assert s["mean_abs"].max() <= tol["channel_mean_abs"], (it.im_file, s)
            assert np.abs(s["mean"]).max() <= tol["channel_mean"], (it.im_file, s)
            assert s["psnr"] >= tol["min_psnr"], (it.im_file, s)
            spec_ok += bool(s["mean_abs"].max() <= 1.0 and np.abs(s["mean"]).max() <= 0.25 and s["psnr"] >= 40)
            worst = {
                "mean_abs": max(worst["mean_abs"], float(s["mean_abs"].max())),
                "mean": max(worst["mean"], float(np.abs(s["mean"]).max())),
                "max": max(worst["max"], s["max"]),
                "psnr": min(worst["psnr"], s["psnr"]),
            }
    print(f"level 1 met by {spec_ok}/{len(decode_items)} images")
    print(f"nvJPEG vs cv2 over {len(decode_items)} JPEGs, worst image: {worst}")


@needs_cuda
def test_decode_dispatch_and_stack(decode_items, device):
    """Bytes and pre-decoded images mix in one call, order kept; ``decode`` stacks; CPU backend is exact."""
    data = [torch.frombuffer(bytearray(it.data), dtype=torch.uint8) for it in decode_items[:4]]
    pre = decode_cpu(data[1])
    out = decode_list([data[0], pre, data[2], data[3]], device)
    assert torch.equal(out[1].cpu(), pre)
    st = decode([data[0], pre, data[2], data[3]], device)
    assert st.shape == (4, *pre.shape) and all(torch.equal(st[k], out[k]) for k in range(4))
    cpu = decode_list(data, device, backend="cpu")
    assert all(torch.equal(c.cpu(), decode_cpu(d)) for c, d in zip(cpu, data))
    assert torch.equal(decode_list(data, device)[0], out[0])  # nvJPEG is deterministic


@needs_cuda
def test_nvjpeg_stream_safety(decode_items, device):
    """Decode right after the current stream freed memory that queued kernels still write, from a side-stream thread.

    This is the decode race (torchvision's decoder writing outside the caller's stream order). With the sync in
    ``decode_list`` the decoded images must equal a quiet decode and the queued kernels' result must be intact.
    """
    data = [torch.frombuffer(bytearray(it.data), dtype=torch.uint8) for it in decode_items[:8]]
    quiet = [o.cpu() for o in decode_list(data, device)]
    errors = []

    def producer():
        try:
            side = torch.cuda.Stream(device)
            with torch.cuda.stream(side):
                for _ in range(6):
                    scratch = torch.zeros(len(data) * quiet[0].numel() // 4, dtype=torch.float32, device=device)
                    keep = torch.zeros(1 << 20, dtype=torch.float32, device=device)
                    for _ in range(200):  # long queue of kernels writing `scratch`
                        scratch.add_(1.0)
                    keep += scratch[: 1 << 20]
                    del scratch  # freed while still being written: the decode output may land on this memory
                    outs = decode_list(data, device)
                    side.synchronize()
                    if not all(torch.equal(o.cpu(), q) for o, q in zip(outs, quiet)):
                        errors.append("decoded images differ from a quiet decode")
                    if not torch.all(keep == 200.0):
                        errors.append("kernels queued before the decode were corrupted")
        except Exception as e:  # noqa: BLE001 - surface thread errors in the test
            errors.append(repr(e))

    t = threading.Thread(target=producer)
    t.start()
    main = torch.randn(4096, 4096, device=device)
    for _ in range(20):  # keep the default stream busy meanwhile
        main = torch.tanh(main @ main.T * 1e-3)
    t.join()
    torch.cuda.synchronize(device)
    assert not errors, errors


# Ring buffer ----------------------------------------------------------------------------------------------------------


def _fresh_stream(ds, n, seed):
    """Indices loaded in order, never one that is still in the buffer (the case Ultralytics re-appends)."""
    rng = random.Random(seed)
    out, buf = [], []
    for _ in range(n):
        i = rng.choice([j for j in range(len(ds)) if j not in buf])
        out.append(i)
        buf.append(i)
        if 1 < len(buf) >= ds.max_buffer_length:
            buf.pop(0)
    return out


def test_ring_matches_ultralytics_buffer(syn_root):
    """After every load the ring's window equals ``dataset.buffer`` of the real ``BaseDataset.load_image``."""
    ref = _ds(YOLODataset, syn_root, _hyp(), imgsz=64, batch=8)
    assert ref.max_buffer_length == 64
    ring = RingBuffer(capacity=ref.max_buffer_length, device="cpu", imgsz=64)
    stream = _fresh_stream(ref, 300, 1)
    k = 0
    while k < len(stream):  # pushes of varying size, like batches with and without MixUp partners
        n = 1 + (k % 11)
        chunk = stream[k : k + n]
        for i in chunk:
            ref.load_image(i)
        imgs = torch.zeros((len(chunk), 3, 64, 64), dtype=torch.uint8)
        labels = [ref.labels[i] for i in chunk]
        slots = ring.push(
            imgs,
            [torch.from_numpy(lb["bboxes"]) for lb in labels],
            [torch.from_numpy(lb["cls"]) for lb in labels],
            chunk,
        )
        assert ring.window() == ref.buffer, k
        assert ring.filled() == len(ref.buffer) <= ref.max_buffer_length - 1
        assert sorted(ring.index[s] for s in range(ring.filled())) == sorted(ref.buffer)
        assert [ring.index[s] for s in slots] == chunk
        k += n
    ring.reset()
    assert ring.filled() == 0 and ring.window() == []


def test_ring_partner_sampling_matches_mosaic(syn_root):
    """Partner recency and self-pick rate of ``sample_partners`` match ``Mosaic.get_indexes`` on a full buffer."""
    from ultralytics.data.augment import Mosaic

    ref = _ds(YOLODataset, syn_root, _hyp(), imgsz=64, batch=8)
    mosaic = Mosaic(ref, imgsz=64, p=1.0, n=4)
    ring = RingBuffer(capacity=ref.max_buffer_length, device="cpu", imgsz=64)
    stream = _fresh_stream(ref, 400, 2)
    random.seed(0)
    gen = np.random.default_rng(0)
    age_cpu, age_ring, self_cpu, self_ring = [], [], [], []
    for t, i in enumerate(stream):
        ref.load_image(i)
        (slot,) = ring.push(
            torch.zeros((1, 3, 64, 64), dtype=torch.uint8), [torch.zeros((0, 4))], [torch.zeros(0)], [i]
        )
        if t < 100:  # ramp-up: compare the steady state (full buffer), as in a long training run
            continue
        for _ in range(25):
            parts = mosaic.get_indexes()
            pos = {j: len(ref.buffer) - 1 - n for n, j in enumerate(ref.buffer)}
            age_cpu += [pos[j] for j in parts]
            self_cpu.append(i in parts)
            slots = ring.sample_partners(1, 3, gen)[0]
            age_ring += [(slot - s) % ring.n_slots for s in slots]
            self_ring.append(slot in slots)
    age_cpu, age_ring = np.array(age_cpu), np.array(age_ring)
    assert age_cpu.max() == age_ring.max() == ring.n_slots - 1 and age_cpu.min() == age_ring.min() == 0
    _, p = ks_2samp(age_cpu, age_ring)
    assert p > 1e-3, p
    hc, hr = np.bincount(age_cpu, minlength=63), np.bincount(age_ring, minlength=63)
    exp = (hc + hr) / 2
    chi2 = float((((hc - exp) ** 2 + (hr - exp) ** 2) / exp).sum())
    assert abs(chi2 - 62) < 5 * math.sqrt(2 * 62), chi2
    expected_self = 1 - (62 / 63) ** 3  # buffer of 63 after the push, 3 draws with replacement
    for rate in (np.mean(self_cpu), np.mean(self_ring)):
        se = math.sqrt(expected_self * (1 - expected_self) / len(self_cpu))
        assert abs(rate - expected_self) < 4 * se, (rate, expected_self)


def test_ring_gather_boxes_and_slots():
    ring = RingBuffer(capacity=4, device="cpu", imgsz=8)  # 3 slots
    imgs = torch.arange(4 * 3 * 8 * 8, dtype=torch.int64).remainder(256).to(torch.uint8).view(4, 3, 8, 8)
    boxes = [torch.full((k, 4), float(k)) for k in (1, 2, 0, 3)]
    cls = [torch.full((k, 1), float(10 + k)) for k in (1, 2, 0, 3)]
    assert ring.push(imgs[:2], boxes[:2], cls[:2], [100, 101]) == [0, 1] and ring.filled() == 2
    assert ring.push(imgs[2:], boxes[2:], cls[2:], [102, 103]) == [2, 0] and ring.filled() == 3
    assert ring.window() == [101, 102, 103]
    assert torch.equal(ring.images[0], imgs[3]) and torch.equal(ring.images[2], imgs[2])
    g = ring.gather_boxes(np.array([[0, 1, 2], [1, 1, 0]]))
    assert g["owner"].tolist() == [0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1]
    assert g["tile"].tolist() == [0, 0, 0, 1, 1, 0, 0, 1, 1, 2, 2, 2]
    assert g["bboxes"][:, 0].tolist() == [3, 3, 3, 2, 2, 2, 2, 2, 2, 3, 3, 3]
    assert g["cls"].shape == (12,) and g["cls"][0] == 13
    with pytest.raises(ValueError):
        ring.gather_boxes([[3, 0, 0]])
    with pytest.raises(ValueError):
        ring.push(imgs, boxes, cls)  # 4 images > 3 slots: would evict its own images
    small = RingBuffer(capacity=4, device="cpu", imgsz=8)
    small.push([imgs[0, :, :5, :7]], [torch.zeros((0, 4))], [torch.zeros(0)])
    assert small.hw[0] == (5, 7) and torch.equal(small.images[0, :, :5, :7], imgs[0, :, :5, :7])


@needs_cuda
def test_ring_push_batch_cuda(decode_items, device):
    """Decoded GPU images round-trip through the ring with ``push_batch`` and collated labels."""
    data = [torch.frombuffer(bytearray(it.data), dtype=torch.uint8) for it in decode_items[:3]]
    imgs = decode_list(data, device)
    ring = RingBuffer(64, device=device)
    cls = torch.tensor([[0.0], [1.0], [1.0]])
    bb = torch.rand(3, 4)
    slots = ring.push_batch(imgs, cls, bb, torch.tensor([0, 2, 2]), [7, 8, 9])
    assert slots == [0, 1, 2] and ring.images.device.type == "cuda" and ring.images.shape[0] == 63
    assert all(torch.equal(ring.images[s], im) for s, im in zip(slots, imgs))
    g = ring.gather_boxes([[0, 1, 2]])
    assert g["tile"].tolist() == [0, 2, 2] and torch.equal(g["bboxes"], bb)


def test_ring_feeds_mosaic_stage():
    """The ring plugs into the mosaic stage (``ring.images`` + ``ring.labels``): partners from the valid slots only,
    and the canvas tiles and boxes are the pushed images and labels."""
    from ultralytics.data.gpu_augment import mosaic

    sz = 32
    ring = RingBuffer(capacity=8, device="cpu", imgsz=sz)  # 7 slots
    gen = np.random.default_rng(0)
    for step in range(4):  # 3 pushes of 3 images: the ring wraps
        imgs = torch.from_numpy(gen.integers(0, 255, (3, 3, sz, sz), dtype=np.uint8))
        bb = [torch.tensor([[0.5, 0.5, 0.25, 0.25]] * (k + 1)) for k in range(3)]
        cl = [torch.full((k + 1, 1), float(step)) for k in range(3)]
        main = ring.push(imgs, bb, cl, [10 * step + k for k in range(3)])
        params = mosaic.sample_params(main, ring.filled(), sz, gen)
        assert params.slots[:, 0].tolist() == main and int(params.slots.max()) < ring.filled()
        canvas, boxes = mosaic.apply(ring, params, sz)
        assert canvas.shape == (3, 3, 2 * sz, 2 * sz)
        ref = ring.gather_boxes(params.slots)
        assert torch.equal(boxes.owner, ref["owner"]) and torch.equal(boxes.cls, ref["cls"])
        for v in range(3):  # tile 0 (main) sits left of / above the centre: its bottom-right pixel is the image's
            yc, xc = params.center[v].tolist()
            assert torch.equal(canvas[v, :, yc - 1, xc - 1], ring.images[main[v], :, sz - 1, sz - 1])
