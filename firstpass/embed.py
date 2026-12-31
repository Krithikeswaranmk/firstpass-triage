"""all-MiniLM-L6-v2 through ONNX Runtime. No torch, runs on a small CPU host."""
from __future__ import annotations

import hashlib
import os
import tarfile
import urllib.request
from pathlib import Path

import numpy as np

URL = "https://chroma-onnx-models.s3.amazonaws.com/all-MiniLM-L6-v2/onnx.tar.gz"
SHA256 = "913d7300ceae3b2dbc2c50d1de4baacab4be7b9380491c27fab7418616a16ec3"
HOME = Path(os.environ.get("FIRSTPASS_CACHE", Path.home() / ".cache" / "firstpass"))


def _model_dir() -> Path:
    target = HOME / "minilm"
    if (target / "model.onnx").exists():
        return target
    HOME.mkdir(parents=True, exist_ok=True)
    tar = HOME / "minilm.tar.gz"
    urllib.request.urlretrieve(URL, tar)
    if hashlib.sha256(tar.read_bytes()).hexdigest() != SHA256:
        tar.unlink()
        raise RuntimeError("Embedding model checksum mismatch; refusing to load it.")
    with tarfile.open(tar) as t:
        t.extractall(HOME, filter="data")
    (HOME / "onnx").rename(target)
    tar.unlink()
    return target


class Embedder:
    dim = 384

    def __init__(self, max_tokens: int = 256):
        import onnxruntime as ort
        from tokenizers import Padding, Tokenizer, Truncation

        d = _model_dir()
        tok = Tokenizer.from_file(str(d / "tokenizer.json"))
        tok.truncation = Truncation(max_length=max_tokens)
        tok.padding = Padding()  # pad to the longest text in the batch
        self.tok = tok.compile()
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = os.cpu_count() or 1
        self.sess = ort.InferenceSession(str(d / "model.onnx"), opts, providers=["CPUExecutionProvider"])

    def __call__(self, texts: list[str], batch: int = 64) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), np.float32)
        # Sort by length so a batch is not padded to its longest outlier.
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        for s in range(0, len(order), batch):
            idx = order[s : s + batch]
            enc = self.tok.encode_batch([texts[i] or " " for i in idx])
            ids = np.array([e.ids for e in enc], np.int64)
            mask = np.array([e.attention_mask for e in enc], np.int64)
            hid = self.sess.run(
                None, {"input_ids": ids, "attention_mask": mask, "token_type_ids": np.zeros_like(ids)}
            )[0]
            m = mask[..., None].astype(np.float32)
            v = (hid * m).sum(1) / np.maximum(m.sum(1), 1e-9)
            out[idx] = v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)
        return out
