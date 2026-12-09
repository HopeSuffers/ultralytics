# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""GPU geometry stages (``ultralytics.data.gpu_augment.mosaic`` / ``perspective``) beyond the per-stage harness cases.

- Warp exactness against OpenCV itself on random images and random parameters (perspective and affine, mosaic and
  close-mosaic sizes, odd sizes), on the harness device and on the CPU torch path.
- Fused mosaic + warp equals canvas + warp, bit for bit.
- The full geometry chain from a ring buffer (labels as the loader delivers them) equals Ultralytics' ``Mosaic`` +
  ``RandomPerspective``, and the close-mosaic variant equals ``LetterBox`` + ``RandomPerspective``, on real samples.
- Matrices equal Ultralytics' float32 matrix bit for bit.
- Parameter samplers: ranges, distributions (KS), partner choice uniform over the filled ring.
- Contract hygiene on CUDA: no host sync, the global CUDA RNG untouched, results independent of an enclosing autocast.
"""

from __future__ import annotations

from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import torch
from ultralytics.data.gpu_augment import mosaic as gmosaic
from ultralytics.data.gpu_augment import perspective as gpersp
from ultralytics.data.gpu_augment.contract import FILL, Boxes, MosaicParams

from . import reference as ref
from .adapters.gpu_geometry import chw_rgb, split_samples, xywhn_labels
from .cases import mosaic_border, trainer_autocast
from .compare import assert_ok, compare_samples, ks_2samp
from .params import Mosaic4Params, PerspectiveParams

HYP = SimpleNamespace(degrees=10.0, translate=0.1, scale=0.5, shear=2.0, perspective=0.0005)


def _rand_img(rng: np.random.Generator, h: int, w: int) -> np.ndarray:
    """Structured random BGR image: upsampled noise blocks plus fine noise (edges and gradients everywhere)."""
    a = rng.integers(0, 256, (max(h // 8, 1), max(w // 8, 1), 3), dtype=np.uint8)
    a = cv2.resize(a, (w, h), interpolation=cv2.INTER_LINEAR)
    return np.clip(a.astype(np.int16) + rng.integers(-20, 21, (h, w, 3)), 0, 255).astype(np.uint8)


def _bgr(t: torch.Tensor) -> np.ndarray:
    return np.ascontiguousarray(t.cpu().numpy().transpose(1, 2, 0)[..., ::-1])


def _devices(device: str) -> list[str]:
    return ["cpu"] if device == "cpu" else [device, "cpu"]


# Warp vs OpenCV -------------------------------------------------------------------------------------------------------

WARP_SIZES = [  # (src h, src w, out h, out w): mosaic canvas, close-mosaic, odd and small shapes
    (4096, 4096, 2048, 2048),
    (2048, 2048, 2048, 2048),
    (301, 517, 256, 320),
    (40, 30, 12, 50),
]


@pytest.mark.parametrize("affine", [False, True], ids=["perspective", "affine"])
def test_warp_matches_opencv(device, affine):
    """Every output pixel equals ``cv2.warpPerspective`` / ``cv2.warpAffine`` (border 114), on every device path."""
    rng = np.random.default_rng(1)
    hyp = SimpleNamespace(**{**vars(HYP), "perspective": 0.0 if affine else HYP.perspective})
    hyp_strong = SimpleNamespace(**{**vars(hyp), "degrees": 45.0, "shear": 10.0, "perspective": 0 if affine else 2e-3})
    bad = []
    for k, (hs, ws, ho, wo) in enumerate(WARP_SIZES):
        for j, h in enumerate((hyp, hyp_strong)):
            src = _rand_img(rng, hs, ws)
            p = gpersp.sample_params(1, (hs, ws), (ho, wo), h, rng)
            m = p.M[0].numpy()
            if affine:
                cv = cv2.warpAffine(src, m[:2], dsize=(wo, ho), borderValue=(FILL,) * 3)
            else:
                cv = cv2.warpPerspective(src, m, dsize=(wo, ho), borderValue=(FILL,) * 3)
            for d in _devices(device):
                if d == "cpu" and hs >= 2048 and (k or j):
                    continue  # the CPU path is slow at full size; one full-size case is enough there
                out = _bgr(gpersp.warp(chw_rgb(src)[None].to(d), p, (ho, wo), affine=affine)[0])
                n = int((out != cv).sum())
                if n:
                    bad.append(
                        f"{d} {hs}x{ws}->{ho}x{wo} strong={j}: {n} values differ, max {np.abs(out.astype(int) - cv).max()}"
                    )
    assert not bad, "\n".join(bad)


def test_warp_identity_and_rows(device):
    """Identity M copies the image exactly; ``rows`` reads sources in place (close-mosaic from the ring)."""
    rng = np.random.default_rng(2)
    imgs = torch.stack([chw_rgb(_rand_img(rng, 64, 96)) for _ in range(5)]).to(device)
    p = gpersp.params_from_draws([[0, 0, 0, 1, 0, 0, 0.5, 0.5]] * 3, (64, 96), (64, 96))
    assert (p.M == torch.eye(3)).all()
    out = gpersp.warp(imgs, p, (64, 96), rows=[4, 0, 2])
    assert torch.equal(out, imgs[[4, 0, 2]])


# Fused mosaic + warp --------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("affine", [False, True], ids=["perspective", "affine"])
def test_fused_equals_canvas(device, affine):
    """``warp_mosaic`` (no canvas) is bit-identical to ``warp(mosaic.canvas(...))`` on every device path."""
    rng = np.random.default_rng(3)
    s = 256
    ring = torch.stack([chw_rgb(_rand_img(rng, s, s)) for _ in range(10)])
    hyp = SimpleNamespace(**{**vars(HYP), "degrees": 30.0, "perspective": 0.0 if affine else 2e-3})
    for d in _devices(device):
        r = ring.to(d)
        mp = gmosaic.sample_params(torch.arange(12) % 10, 10, s, rng)
        mp.center[:4] = torch.tensor(
            [[s // 2, s // 2], [3 * s // 2 - 1, 3 * s // 2 - 1], [s // 2, 3 * s // 2 - 1], [s, s]]
        )
        pp = gpersp.sample_params(12, (2 * s, 2 * s), (s, s), hyp, rng)
        a = gpersp.warp(gmosaic.canvas(r, mp, s), pp, (s, s), affine=affine)
        b = gpersp.warp_mosaic(r, mp, pp, s, affine=affine)
        assert torch.equal(a, b), f"{d}: {(a != b).sum().item()} values differ"


def test_canvas_matches_ultralytics_layout(device):
    """The canvas equals ``_mosaic4``'s for extreme centres (pure copies + 114 fill)."""
    rng = np.random.default_rng(4)
    s = 64
    tiles = [_rand_img(rng, s, s) for _ in range(4)]
    from .samples import Sample

    group = [Sample(img=t, bboxes=np.zeros((0, 4), np.float32), cls=np.zeros((0, 1), np.float32)) for t in tiles]
    ring = (torch.stack([chw_rgb(t) for t in tiles]).to(device), [xywhn_labels(g) for g in group])
    lo, hi = gmosaic.center_range(s)
    for yc, xc in [(lo, lo), (hi - 1, hi - 1), (lo, hi - 1), (s, s), (lo + 3, hi - 7)]:
        expect = ref.mosaic4_ref(group, Mosaic4Params(xc=xc, yc=yc), s).canonical().img
        mp = MosaicParams(slots=torch.arange(4).view(1, 4), center=torch.tensor([[yc, xc]]))
        got = _bgr(gmosaic.apply(ring, mp, s)[0][0])
        assert np.array_equal(got, expect), (yc, xc)


# Real-data chains vs Ultralytics ----------------------------------------------------------------------------------------


def test_mosaic_perspective_chain_matches_ultralytics(samples, hyp, imgsz, device):
    """Ring + fused ``apply_mosaic`` == Ultralytics ``Mosaic._mosaic4`` -> ``RandomPerspective``, captured draws."""
    from .cases import _borderline, mosaic_groups

    groups = mosaic_groups(samples)
    ring_imgs = torch.stack([chw_rgb(s.canonical().img) for s in samples]).to(device)
    ring = (ring_imgs, [xywhn_labels(s) for s in samples])
    n = len(samples)
    refs, mps, pps, borderline = [], [], [], []
    for i, g in enumerate(groups):
        mp, m = ref.capture_mosaic4(g, imgsz, 7000 + i)
        pp, out = ref.capture_perspective(m, hyp, mosaic_border(imgsz), 7100 + i)
        refs.append(out)
        borderline.append(_borderline(m, pp))
        mps.append(([i, (i + 1) % n, (i + 2) % n, (i + 3) % n], [mp.yc, mp.xc]))
        pps.append(
            [
                pp.perspective_x,
                pp.perspective_y,
                pp.angle,
                pp.scale,
                pp.shear_x,
                pp.shear_y,
                pp.translate_x,
                pp.translate_y,
            ]
        )
    mparams = MosaicParams(slots=torch.tensor([m[0] for m in mps]), center=torch.tensor([m[1] for m in mps]))
    pparams = gpersp.params_from_draws(pps, (2 * imgsz, 2 * imgsz), (imgsz, imgsz))
    with trainer_autocast(device):
        img, boxes = gpersp.apply_mosaic(ring, mparams, pparams, imgsz, affine=not hyp.perspective)
    outs = split_samples(img, boxes)
    reps = [
        compare_samples(r, o, "perspective", borderline=b, name=f"chain[{i}]")
        for i, (r, o, b) in enumerate(zip(refs, outs, borderline))
    ]
    assert_ok(reps)


def test_close_mosaic_matches_ultralytics(samples, hyp, imgsz, device):
    """Close-mosaic phase: ``boxes_from_labels`` + ``apply`` on ring rows == ``LetterBox`` + ``RandomPerspective``."""
    from .cases import _borderline

    lb = [ref.letterbox_ref(s, (imgsz, imgsz)) for s in samples]
    caps = [ref.capture_perspective(s, hyp, (0, 0), 7200 + i) for i, s in enumerate(lb)]
    draws = [
        [p.perspective_x, p.perspective_y, p.angle, p.scale, p.shear_x, p.shear_y, p.translate_x, p.translate_y]
        for p, _ in caps
    ]
    ring = torch.stack([chw_rgb(s.canonical().img) for s in samples]).to(device)
    rows = list(range(len(samples)))[::-1]  # read the images in place, out of order
    pp = gpersp.params_from_draws([draws[r] for r in rows], (imgsz, imgsz), (imgsz, imgsz))
    boxes = gpersp.boxes_from_labels([xywhn_labels(samples[r]) for r in rows], (imgsz, imgsz))
    boxes = Boxes(*(t.to(device) for t in (boxes.xyxy, boxes.cls, boxes.owner, boxes.valid)))
    with trainer_autocast(device):
        img, out = gpersp.apply(ring, boxes, pp, (imgsz, imgsz), affine=not hyp.perspective, rows=rows)
    outs = split_samples(img, out)
    reps = [
        compare_samples(caps[r][1], o, "perspective", borderline=_borderline(lb[r], caps[r][0]), name=f"close[{r}]")
        for r, o in zip(rows, outs)
    ]
    assert_ok(reps)


def test_matrix_bit_identical():
    """``build_matrix`` equals the harness' copy of ``RandomPerspective.affine_transform`` bit for bit."""
    rng = np.random.default_rng(5)
    for src, out, border in (((4096, 4096), (2048, 2048), (-1024, -1024)), ((2048, 2048), (2048, 2048), (0, 0))):
        p = gpersp.sample_params(200, src, out, HYP, rng)
        for d, m in zip(p.draws.tolist(), p.M.numpy()):
            hp = PerspectiveParams(*d, border=border)
            assert np.array_equal(hp.matrix(src), m)
        assert p.M.dtype == torch.float32 and p.sc.dtype == torch.float32 and p.draws.dtype == torch.float64
        assert torch.equal(p.sc, p.draws[:, 3].float())


# Parameter samplers ---------------------------------------------------------------------------------------------------


def _ks_uniform(x: np.ndarray, lo: float, hi: float) -> float:
    ref_u = np.random.default_rng(123).uniform(lo, hi, len(x))
    return ks_2samp(x, ref_u)[1]


@pytest.mark.parametrize("gen_kind", ["numpy", "torch"])
def test_perspective_sampler(gen_kind):
    gen = np.random.default_rng(6) if gen_kind == "numpy" else torch.Generator().manual_seed(6)
    p = gpersp.sample_params(20000, (4096, 4096), (2048, 2048), HYP, gen)
    lo, hi = gpersp.draw_bounds(HYP)
    d = p.draws.numpy()
    assert (d >= lo).all() and (d <= hi).all()
    for k in range(8):
        assert _ks_uniform(d[:, k], lo[k], hi[k]) > 1e-3, f"draw {k} not uniform"
    assert np.corrcoef(d[:, 2], d[:, 3])[0, 1] ** 2 < 1e-3  # independent columns


@pytest.mark.parametrize("gen_kind", ["numpy", "torch"])
def test_mosaic_sampler(gen_kind):
    gen = np.random.default_rng(7) if gen_kind == "numpy" else torch.Generator().manual_seed(7)
    n, k, imgsz = 30000, 64, 2048
    mains = torch.arange(n) % k
    p = gmosaic.sample_params(mains, k, imgsz, gen)
    assert p.slots.shape == (n, 4) and p.center.shape == (n, 2)
    assert p.slots.dtype == torch.int64 and p.center.dtype == torch.int64 and p.slots.device.type == "cpu"
    assert torch.equal(p.slots[:, 0], mains)
    partners = p.slots[:, 1:].numpy().ravel()
    counts = np.bincount(partners, minlength=k)
    chi2 = ((counts - len(partners) / k) ** 2 / (len(partners) / k)).sum()
    assert chi2 < 63 + 5 * np.sqrt(2 * 63), f"partners not uniform over the ring (chi2 {chi2:.1f})"
    self_rate = (p.slots[:, 1:] == p.slots[:, :1]).any(1).float().mean().item()
    expect = 1 - (63 / 64) ** 3  # a mosaic reuses its own main image ~4.6 % of the time
    assert abs(self_rate - expect) < 4 * np.sqrt(expect * (1 - expect) / n)
    lo, hi = gmosaic.center_range(imgsz)
    c = p.center.numpy()
    assert c.min() == lo and c.max() == hi - 1  # int(uniform(1024, 3072)) covers 1024..3071
    for col in (0, 1):
        assert _ks_uniform(c[:, col] + 0.5, lo, hi) > 1e-3
    # a partially filled ring (training start) or an explicit slot set
    p2 = gmosaic.sample_params([3, 5], [3, 5, 9], imgsz, np.random.default_rng(0))
    assert set(p2.slots[:, 1:].ravel().tolist()) <= {3, 5, 9}


# Contract hygiene on CUDA ---------------------------------------------------------------------------------------------


def _cuda(device: str) -> str:
    if not str(device).startswith("cuda") or not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    return device


def _ring_inputs(device, s=128, k=12, v=9, seed=8):
    rng = np.random.default_rng(seed)
    imgs = torch.stack([chw_rgb(_rand_img(rng, s, s)) for _ in range(k)]).to(device)
    labels = []
    for _ in range(k):
        n = int(rng.integers(0, 12))
        xy = rng.uniform(0.05, 0.95, (n, 2))
        wh = rng.uniform(0.01, 0.2, (n, 2))
        labels.append(
            (
                torch.from_numpy(rng.integers(0, 2, n).astype(np.float32)).to(device),
                torch.from_numpy(np.concatenate([xy, wh], 1).astype(np.float32)).to(device),
            )
        )
    return (imgs, labels), rng


def test_no_sync_no_cuda_rng(device):
    """Sampling + fused/canvas paths + box math issue no host sync and never touch the CUDA generator."""
    device = _cuda(device)
    (imgs, labels), rng = _ring_inputs(device)
    s, v = imgs.shape[-1], 9
    gpersp.apply_mosaic(
        (imgs, labels),
        gmosaic.sample_params(torch.arange(v), 12, s, rng),
        gpersp.sample_params(v, (2 * s, 2 * s), (s, s), HYP, rng),
        s,
    )  # warm-up (Triton JIT)
    torch.cuda.synchronize(device)
    state = torch.cuda.get_rng_state(device)
    torch.cuda.set_sync_debug_mode("error")
    try:
        with pytest.raises(RuntimeError):  # the detector is live: a deliberate sync must raise
            torch.ones(1, device=device).item()
        mp = gmosaic.sample_params(torch.arange(v), 12, s, rng)
        pp = gpersp.sample_params(v, (2 * s, 2 * s), (s, s), HYP, rng)
        img, boxes = gpersp.apply_mosaic((imgs, labels), mp, pp, s)
        canvas, cboxes = gmosaic.apply((imgs, labels), mp, s)
        img2, boxes2 = gpersp.apply(canvas, cboxes, pp, (s, s))
        cp = gpersp.sample_params(v, (s, s), (s, s), HYP, rng)
        img3, boxes3 = gpersp.apply(imgs, gpersp.boxes_from_labels(labels[:v], (s, s)), cp, (s, s), rows=list(range(v)))
    finally:
        torch.cuda.set_sync_debug_mode(0)
    assert torch.equal(torch.cuda.get_rng_state(device), state), "global CUDA RNG consumed"
    assert torch.equal(img, img2)
    assert torch.equal(boxes.xyxy, boxes2.xyxy) and torch.equal(boxes.valid, boxes2.valid)
    assert img3.shape == (v, 3, s, s) and boxes3.xyxy.dtype == torch.float32


def test_autocast_invariant(device):
    """Results are identical inside an enabled autocast (the trainer's ``preprocess_batch`` context)."""
    device = _cuda(device)
    (imgs, labels), rng = _ring_inputs(device, seed=9)
    s, v = imgs.shape[-1], 9
    mp = gmosaic.sample_params(torch.arange(v), 12, s, rng)
    pp = gpersp.sample_params(v, (2 * s, 2 * s), (s, s), HYP, rng)
    a_img, a_box = gpersp.apply_mosaic((imgs, labels), mp, pp, s)
    with torch.autocast("cuda", enabled=True):
        b_img, b_box = gpersp.apply_mosaic((imgs, labels), mp, pp, s)
    assert torch.equal(a_img, b_img)
    assert b_box.xyxy.dtype == torch.float32 and torch.equal(a_box.xyxy, b_box.xyxy)
    assert torch.equal(a_box.valid, b_box.valid)


def test_boxes_match_cpu_path(device):
    """Box math on the device equals the same math on the CPU (float32, no fp16, same filter decisions)."""
    device = _cuda(device)
    (imgs, labels), rng = _ring_inputs(device, seed=10)
    s, v = imgs.shape[-1], 9
    mp = gmosaic.sample_params(torch.arange(v), 12, s, rng)
    pp = gpersp.sample_params(v, (2 * s, 2 * s), (s, s), HYP, rng)
    gb = gpersp.transform_boxes(gmosaic.boxes(labels, mp, s), pp, (s, s))
    cpu_labels = [(c.cpu(), b.cpu()) for c, b in labels]
    cb = gpersp.transform_boxes(gmosaic.boxes(cpu_labels, mp, s), pp, (s, s))
    assert torch.allclose(gb.xyxy.cpu(), cb.xyxy, atol=1e-3, rtol=0)
    assert torch.equal(gb.valid.cpu(), cb.valid) and torch.equal(gb.owner.cpu(), cb.owner)


def test_side_stream_producer_thread(device):
    """The integration runs the stages in a producer thread on a side CUDA stream: same results as inline."""
    import threading

    device = _cuda(device)
    (imgs, labels), rng = _ring_inputs(device, seed=11)
    s, v = imgs.shape[-1], 9
    mp = gmosaic.sample_params(torch.arange(v), 12, s, rng)
    pp = gpersp.sample_params(v, (2 * s, 2 * s), (s, s), HYP, rng)
    a_img, a_box = gpersp.apply_mosaic((imgs, labels), mp, pp, s)
    out = {}

    def producer():
        side = torch.cuda.Stream(device)
        with torch.cuda.stream(side):
            img, box = gpersp.apply_mosaic((imgs, labels), mp, pp, s)
            out["ev"] = torch.cuda.Event()
            out["ev"].record(side)
        out["img"], out["box"] = img, box

    t = threading.Thread(target=producer)
    t.start()
    t.join()
    torch.cuda.current_stream(device).wait_event(out["ev"])
    assert torch.equal(a_img, out["img"])
    assert torch.equal(a_box.xyxy, out["box"].xyxy) and torch.equal(a_box.valid, out["box"].valid)
