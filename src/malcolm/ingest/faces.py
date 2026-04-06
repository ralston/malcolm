import numpy as np
import structlog
from PIL import Image

log = structlog.get_logger()

_app = None


def _ensure_loaded():
    global _app
    if _app is not None:
        return _app

    from insightface.app import FaceAnalysis

    log.info("loading_insightface", model="buffalo_l")
    _app = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])
    _app.prepare(ctx_id=0, det_size=(640, 640))
    log.info("insightface_loaded")
    return _app


def detect_faces(image: Image.Image) -> list[dict]:
    """Detect faces in a PIL image and return embeddings + bounding boxes.

    Returns list of dicts with keys: embedding (512-dim np.array), bbox [x1,y1,x2,y2].
    """
    app = _ensure_loaded()

    img_array = np.array(image)
    # InsightFace expects BGR
    if img_array.ndim == 3 and img_array.shape[2] == 3:
        img_array = img_array[:, :, ::-1]

    faces = app.get(img_array)

    results = []
    for face in faces:
        if face.embedding is None:
            continue
        embedding = face.embedding / np.linalg.norm(face.embedding)
        results.append({
            "embedding": embedding.astype(np.float32),
            "bbox": face.bbox.tolist(),  # [x1, y1, x2, y2]
        })

    return results


def extract_face_crop(image: Image.Image, bbox: list[float], padding: float = 0.3) -> Image.Image:
    """Crop a face from an image with some padding for context."""
    x1, y1, x2, y2 = bbox
    w, h = x2 - x1, y2 - y1
    # Add padding
    x1 = max(0, x1 - w * padding)
    y1 = max(0, y1 - h * padding)
    x2 = min(image.width, x2 + w * padding)
    y2 = min(image.height, y2 + h * padding)
    return image.crop((int(x1), int(y1), int(x2), int(y2)))
