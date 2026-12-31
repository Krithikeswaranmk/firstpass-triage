"""The same embedding model for a machine with 512 MB of memory: one text at a time, no memory pool."""
from __future__ import annotations

import numpy as np
import onnxruntime as ort

from .embed import Embedder, _model_dir


class SmallEmbedder(Embedder):
    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        del self.sess
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.enable_cpu_mem_arena = False
        opts.enable_mem_pattern = False
        self.sess = ort.InferenceSession(str(_model_dir() / "model.onnx"), opts, providers=["CPUExecutionProvider"])

    def __call__(self, texts: list[str], batch: int = 1) -> np.ndarray:
        return super().__call__(texts, batch)
