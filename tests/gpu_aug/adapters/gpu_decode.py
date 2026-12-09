# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""``gpu_decode``: the GPU decode stage (``ultralytics.data.gpu_augment.decode``) in the parity harness.

``GPU_AUG_IMPL=gpu_decode`` runs ``test_stage_parity.py::test_decode`` (level 1) on nvJPEG; ``gpu_decode_cpu`` runs
the CPU-decode fallback (``cv2`` as in the DataLoader workers), which must be exact.
"""

from __future__ import annotations

import numpy as np
import torch

from ..registry import StageImpl, register
from ..samples import Sample

CHUNK = 16  # images per batched decode call, like a training batch (8 mains + MixUp partners)


@register("gpu_decode")
class GpuDecode(StageImpl):
    """nvJPEG batched decode through ``decode_list`` (stream sync before every call)."""

    backend = "nvjpeg"

    def decode(self, data):
        from ultralytics.data.gpu_augment.decode import decode_list

        out = []
        for i in range(0, len(data), CHUNK):
            items = [torch.frombuffer(bytearray(d), dtype=torch.uint8) for d in data[i : i + CHUNK]]
            for img in decode_list(items, self.device, backend=self.backend):
                out.append(
                    Sample(
                        img=img.cpu(),
                        bboxes=np.zeros((0, 4), np.float32),
                        cls=np.zeros((0, 1), np.float32),
                        channels="rgb",
                        layout="chw",
                    )
                )
        return out


@register("gpu_decode_cpu")
class GpuDecodeCpuFallback(GpuDecode):
    """The CPU fallback backend (``cv2.imdecode`` + upload)."""

    backend = "cpu"
