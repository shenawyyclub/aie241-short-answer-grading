"""Frozen MiniLM sentence encoder using the official ONNX weights on CPU."""
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import onnxruntime as ort
from tokenizers import Padding, Tokenizer, Truncation

from .preprocess import clean_text

ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT / "config.yaml").read_text())


def model_file(name):
    """Keep a verified local copy for offline reruns."""
    model = CONFIG["model"]
    path = ROOT / "models" / model.split("/")[-1] / name.replace("/", "_")
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        url = f"https://huggingface.co/{model}/resolve/{CONFIG['revision']}/{name}"
        with urlopen(url, timeout=120) as response:
            raw = response.read()
    else:
        raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != CONFIG["sha256"][name]:
        raise ValueError(f"Unexpected file digest for {name}")
    if not path.exists():
        path.write_bytes(raw)
    return path


def pool(hidden, mask):
    """Mean over non-padding positions followed by L2 normalization."""
    weights = mask[..., None].astype(np.float32)
    means = (hidden * weights).sum(axis=1) / weights.sum(axis=1).clip(min=1)
    return means / np.maximum(np.linalg.norm(means, axis=1, keepdims=True), 1e-12)


class SentenceEncoder:
    def __init__(self):
        self.tokenizer = Tokenizer.from_file(str(model_file("tokenizer.json")))
        self.tokenizer.truncation = Truncation(CONFIG["max_length"])
        self.tokenizer.padding = Padding()
        self.tokenizer = self.tokenizer.compile()
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        self.session = ort.InferenceSession(str(model_file("onnx/model.onnx")),
                                            options, providers=["CPUExecutionProvider"])

    def batch(self, texts):
        cleaned = [clean_text(t) for t in texts]
        if not cleaned or not all(cleaned):
            raise ValueError("Provide non-empty answers")
        encodings = self.tokenizer.encode_batch(cleaned)
        ids = np.array([e.ids for e in encodings], dtype=np.int64)
        mask = np.array([e.attention_mask for e in encodings], dtype=np.int64)
        inputs = {"input_ids": ids, "attention_mask": mask, "token_type_ids": np.zeros_like(ids)}
        hidden = self.session.run(None, inputs)[0]
        return pool(hidden, mask), encodings, hidden.shape

    def similarities(self, frame):
        # Reuse each distinct string and group similar lengths to reduce padding.
        refs = frame.instructor_answer.tolist()
        answers = frame.student_answer.tolist()
        texts = sorted(set(refs + answers), key=lambda s: (len(s), s))
        vectors = {}
        step = CONFIG["batch_size"]
        for i in range(0, len(texts), step):
            batch = texts[i:i + step]
            embeddings, _, _ = self.batch(batch)
            vectors.update(zip(batch, embeddings))
        return np.array([vectors[r] @ vectors[a] for r, a in zip(refs, answers)],
                        dtype=float).clip(-1, 1)
