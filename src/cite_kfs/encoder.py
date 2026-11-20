"""Prepare frozen CLIP and frame-difference features once per video."""

import numpy as np
from PIL import Image

from .selector import VideoFeatures, normalize_curve


class ClipEncoder:
    """Encode RGB frames and factor prompts into the same unit-vector space."""

    def __init__(self, model_name, device=None, revision=None):
        import torch
        from transformers import CLIPModel, CLIPProcessor

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = CLIPModel.from_pretrained(model_name, revision=revision).eval().to(self.device)
        self.processor = CLIPProcessor.from_pretrained(model_name, revision=revision, use_fast=False)

    def _encode(self, inputs, feature_function):
        import torch

        with torch.inference_mode():
            projected = feature_function(**inputs.to(self.device))
            return torch.nn.functional.normalize(projected, dim=-1).float().cpu().numpy()

    def encode_images(self, images):
        inputs = self.processor(images=images, return_tensors="pt")
        return self._encode(inputs, self.model.get_image_features)

    def encode_texts(self, texts):
        inputs = self.processor(text=texts, padding=True, truncation=True, return_tensors="pt")
        return self._encode(inputs, self.model.get_text_features)


def prepare_video(frame_paths, encoder, batch_size=32):
    """Decode in the supplied order, holding at most one image batch in memory.

    Motion is the absolute grayscale difference from the preceding frame.
    A zero-difference frame inherits the last centroid. The first frame has
    zero magnitude and an initial centroid at the origin, as in Sa2vaNew.
    """
    if batch_size < 1 or not frame_paths:
        raise ValueError("A positive batch size and at least one frame are required.")
    length = len(frame_paths)
    magnitude = np.zeros(length, dtype=np.float32)
    x_centers = np.zeros(length, dtype=np.float32)
    y_centers = np.zeros(length, dtype=np.float32)
    previous = None
    embeddings = []
    for start in range(0, length, batch_size):
        images = []
        for idx, path in enumerate(frame_paths[start:start + batch_size], start=start):
            with Image.open(path) as source:
                image = source.convert("RGB")
            gray = np.asarray(image.convert("L"), dtype=np.float32) / 255.0
            if previous is None:
                y_coords, x_coords = np.ogrid[:gray.shape[0], :gray.shape[1]]
            else:
                if previous.shape != gray.shape:
                    raise ValueError(f"Frame dimensions changed at {path}.")
                diff = np.abs(gray - previous)
                total = float(diff.sum())
                magnitude[idx] = total
                if total > 1e-8:
                    x_centers[idx] = (diff * x_coords).sum() / total
                    y_centers[idx] = (diff * y_coords).sum() / total
                else:
                    x_centers[idx] = x_centers[idx - 1]
                    y_centers[idx] = y_centers[idx - 1]
            previous = gray
            images.append(image)
        embeddings.append(encoder.encode_images(images))
    return VideoFeatures(
        np.concatenate(embeddings), normalize_curve(magnitude),
        np.diff(x_centers, prepend=np.float32(0.0)), np.diff(y_centers, prepend=np.float32(0.0)),
    )
