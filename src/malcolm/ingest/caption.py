from pathlib import Path

import structlog
from PIL import Image

log = structlog.get_logger()

_model = None
_processor = None
_config = None

MODEL_PATH = "mlx-community/Qwen2.5-VL-3B-Instruct-4bit"

CAPTION_PROMPT = (
    "Describe this TV show scene in one sentence. "
    "Focus on who is present, what they are doing, their expressions, and the setting."
)


def _ensure_loaded():
    global _model, _processor, _config
    if _model is not None:
        return

    from mlx_vlm import load
    from mlx_vlm.utils import load_config

    log.info("loading_vlm", model=MODEL_PATH)
    _model, _processor = load(MODEL_PATH)
    _config = load_config(MODEL_PATH)
    log.info("vlm_loaded")


def caption_image(image_path: str | Path) -> str:
    """Generate a caption for a single image."""
    _ensure_loaded()

    from mlx_vlm import generate
    from mlx_vlm.prompt_utils import apply_chat_template

    formatted = apply_chat_template(
        _processor, _config, CAPTION_PROMPT, num_images=1,
    )

    result = generate(
        _model, _processor, formatted, [str(image_path)],
        verbose=False, max_tokens=150,
    )
    return result.text.strip()


def caption_frames(frame_paths: list[Path], max_per_scene: int = 3) -> list[str]:
    """Caption a list of frames (typically keyframes from a scene).

    Captions up to max_per_scene frames evenly spaced through the list.
    Returns list of caption strings.
    """
    if not frame_paths:
        return []

    # Pick evenly spaced frames
    if len(frame_paths) <= max_per_scene:
        selected = frame_paths
    else:
        step = len(frame_paths) / max_per_scene
        selected = [frame_paths[int(i * step)] for i in range(max_per_scene)]

    captions = []
    for fp in selected:
        try:
            cap = caption_image(fp)
            captions.append(cap)
        except Exception as e:
            log.warning("caption_failed", frame=str(fp), error=str(e))

    return captions
