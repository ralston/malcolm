from dataclasses import dataclass
from pathlib import Path

import structlog

log = structlog.get_logger()

_model = None


@dataclass
class TranscriptSegment:
    start_sec: float
    end_sec: float
    text: str


def _ensure_loaded():
    global _model
    if _model is not None:
        return _model

    from parakeet_mlx import from_pretrained

    log.info("loading_parakeet")
    _model = from_pretrained("mlx-community/parakeet-tdt-0.6b-v2")
    log.info("parakeet_loaded")
    return _model


def transcribe(audio_path: Path) -> list[TranscriptSegment]:
    """Transcribe audio using parakeet-mlx (native Metal, ~14x faster than faster-whisper).

    Returns a list of transcript segments with timestamps.
    """
    model = _ensure_loaded()

    log.info("transcribing", audio=audio_path.name, engine="parakeet-mlx")

    result = model.transcribe(str(audio_path))

    segments = []
    for sentence in result.sentences:
        text = sentence.text.strip()
        if text:
            segments.append(TranscriptSegment(
                start_sec=sentence.start,
                end_sec=sentence.end,
                text=text,
            ))

    log.info("transcribed", audio=audio_path.name, segments=len(segments))
    return segments
