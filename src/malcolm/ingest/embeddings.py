import numpy as np
import open_clip
import structlog
import torch
from PIL import Image

from malcolm.config import settings

log = structlog.get_logger()


class CLIPEmbedder:
    """Manages OpenCLIP model for computing image and text embeddings."""

    def __init__(self):
        self._model = None
        self._preprocess = None
        self._tokenizer = None
        self._device = None

    def _ensure_loaded(self):
        if self._model is not None:
            return

        if torch.backends.mps.is_available():
            self._device = torch.device("mps")
        elif torch.cuda.is_available():
            self._device = torch.device("cuda")
        else:
            self._device = torch.device("cpu")

        log.info("loading_clip", model=settings.clip_model,
                 pretrained=settings.clip_pretrained, device=str(self._device))

        self._model, _, self._preprocess = open_clip.create_model_and_transforms(
            settings.clip_model, pretrained=settings.clip_pretrained,
        )
        self._model = self._model.to(self._device).eval()
        self._tokenizer = open_clip.get_tokenizer(settings.clip_model)

        log.info("clip_loaded", device=str(self._device))

    def embed_images(self, images: list[Image.Image]) -> np.ndarray:
        """Compute CLIP embeddings for a batch of PIL images.

        Returns array of shape (N, CLIP_DIM) with L2-normalized embeddings.
        """
        self._ensure_loaded()

        all_embeddings = []
        for i in range(0, len(images), settings.clip_batch_size):
            batch = images[i : i + settings.clip_batch_size]
            tensors = torch.stack([self._preprocess(img) for img in batch])
            tensors = tensors.to(self._device)

            with torch.no_grad(), torch.amp.autocast(device_type=str(self._device)):
                features = self._model.encode_image(tensors)
                features = features / features.norm(dim=-1, keepdim=True)

            all_embeddings.append(features.cpu().numpy())

        return np.concatenate(all_embeddings, axis=0).astype(np.float32)

    def embed_text(self, text: str) -> np.ndarray:
        """Compute CLIP embedding for a text query.

        Returns array of shape (CLIP_DIM,) with L2-normalized embedding.
        """
        self._ensure_loaded()

        tokens = self._tokenizer([text]).to(self._device)
        with torch.no_grad(), torch.amp.autocast(device_type=str(self._device)):
            features = self._model.encode_text(tokens)
            features = features / features.norm(dim=-1, keepdim=True)

        return features.cpu().numpy().flatten().astype(np.float32)

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        """Compute CLIP embeddings for multiple text strings.

        Returns array of shape (N, CLIP_DIM) with L2-normalized embeddings.
        """
        self._ensure_loaded()

        all_embeddings = []
        for i in range(0, len(texts), settings.clip_batch_size):
            batch = texts[i : i + settings.clip_batch_size]
            tokens = self._tokenizer(batch).to(self._device)

            with torch.no_grad(), torch.amp.autocast(device_type=str(self._device)):
                features = self._model.encode_text(tokens)
                features = features / features.norm(dim=-1, keepdim=True)

            all_embeddings.append(features.cpu().numpy())

        return np.concatenate(all_embeddings, axis=0).astype(np.float32)
