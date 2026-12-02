"""Frozen CLIP ViT-B/32 image embeddings on CPU."""

from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps

from .files import digest_file
from .prepare import ENCODER_SHA256

PREPROCESSING_VERSION = "clip-rgb-bicubic-v1"
MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)


def preprocess(image: Image.Image) -> np.ndarray:
    # Resize the central square directly to bound memory for extreme aspect ratios.
    image = ImageOps.exif_transpose(image).convert("RGB")
    width, height = image.size
    side = min(width, height)
    left, top = (width - side) / 2, (height - side) / 2
    resized = image.resize((224, 224), Image.Resampling.BICUBIC, box=(left, top, left + side, top + side))
    rgb = np.asarray(resized, dtype=np.float32)
    return ((rgb / 255 - MEAN) / STD).transpose(2, 0, 1)


class Encoder:
    def __init__(self, path: Path):
        if not path.is_file() or digest_file(path) != ENCODER_SHA256:
            raise ValueError("The CLIP weights are missing or changed. Run python -m media_origin.prepare encoder.")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        self.session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])

    def embed(self, images: tuple[Image.Image, ...]) -> np.ndarray:
        batch = np.stack([preprocess(image) for image in images])
        (features,) = self.session.run(["image_embeds"], {"pixel_values": batch})
        return features / np.maximum(np.linalg.norm(features, axis=1, keepdims=True), 1e-12)
