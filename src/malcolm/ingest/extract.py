import json
import subprocess
from pathlib import Path

import structlog
from PIL import Image

from malcolm.config import settings

log = structlog.get_logger()


def get_duration(video_path: Path) -> float:
    """Get video duration in seconds using ffprobe."""
    result = subprocess.run(
        [
            "ffprobe", "-v", "quiet",
            "-print_format", "json",
            "-show_format",
            str(video_path),
        ],
        capture_output=True, text=True, check=True,
    )
    info = json.loads(result.stdout)
    return float(info["format"]["duration"])


def _find_english_audio_stream(video_path: Path) -> int | None:
    """Find the index of the English audio stream using ffprobe.

    Returns the stream index, or None if no English track is found
    (in which case ffmpeg will use its default).
    """
    result = subprocess.run(
        [
            "ffprobe", "-v", "quiet",
            "-print_format", "json",
            "-show_streams", "-select_streams", "a",
            str(video_path),
        ],
        capture_output=True, text=True, check=True,
    )
    data = json.loads(result.stdout)
    streams = data.get("streams", [])

    if len(streams) <= 1:
        return None  # single track or no audio, let ffmpeg handle it

    # Look for English track
    for s in streams:
        lang = s.get("tags", {}).get("language", "").lower()
        if lang in ("eng", "en", "english"):
            stream_idx = s["index"]
            log.info("selected_english_audio", stream_index=stream_idx,
                     total_audio_tracks=len(streams))
            return stream_idx

    # No English tag found — check for "und" (undefined) as first track
    # or just return None to use default
    log.warning("no_english_audio_found", video=video_path.name,
                tracks=[s.get("tags", {}).get("language", "?") for s in streams])
    return None


def _audio_map_args(video_path: Path) -> list[str]:
    """Return ffmpeg -map args to select the English audio track."""
    idx = _find_english_audio_stream(video_path)
    if idx is not None:
        return ["-map", "0:v:0", "-map", f"0:{idx}"]
    return []


def extract_frames(video_path: Path, output_dir: Path, fps: float | None = None) -> list[Path]:
    """Extract frames from video at the configured FPS rate.

    Returns list of frame image paths sorted by frame number.
    """
    fps = fps or settings.fps
    output_dir.mkdir(parents=True, exist_ok=True)
    pattern = output_dir / "frame_%06d.jpg"

    subprocess.run(
        [
            "ffmpeg", "-i", str(video_path),
            "-vf", f"fps={fps}",
            "-q:v", "2",
            str(pattern),
        ],
        capture_output=True, check=True,
    )

    frames = sorted(output_dir.glob("frame_*.jpg"))
    log.info("extracted_frames", video=video_path.name, count=len(frames), fps=fps)
    return frames


def extract_audio(video_path: Path, output_path: Path) -> Path:
    """Extract English audio from video as 16kHz mono WAV (Whisper's expected format)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    idx = _find_english_audio_stream(video_path)
    map_args = ["-map", f"0:{idx}"] if idx is not None else []

    subprocess.run(
        [
            "ffmpeg", "-i", str(video_path),
            *map_args,
            "-vn",
            "-acodec", "pcm_s16le",
            "-ar", "16000",
            "-ac", "1",
            "-y",
            str(output_path),
        ],
        capture_output=True, check=True,
    )

    log.info("extracted_audio", video=video_path.name, output=output_path.name)
    return output_path


def extract_clip(episode_path: Path, start_sec: float, end_sec: float,
                 output_path: Path, browser_compat: bool = False) -> Path:
    """Extract a clip from an episode between start and end timestamps."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    audio_map = _audio_map_args(episode_path)

    if browser_compat:
        cmd = [
            "ffmpeg",
            "-ss", str(start_sec),
            "-to", str(end_sec),
            "-i", str(episode_path),
            *(audio_map if audio_map else []),
            "-c:v", "libx264", "-preset", "fast", "-crf", "23",
            "-c:a", "aac", "-b:a", "128k",
            "-movflags", "+faststart",
            "-y",
            str(output_path),
        ]
    else:
        cmd = [
            "ffmpeg",
            "-ss", str(start_sec),
            "-to", str(end_sec),
            "-i", str(episode_path),
            *(audio_map if audio_map else []),
            "-c", "copy",
            "-y",
            str(output_path),
        ]

    subprocess.run(cmd, capture_output=True, check=True)

    log.info("extracted_clip", episode=episode_path.name,
             start=start_sec, end=end_sec, output=output_path.name)
    return output_path


def load_frame(frame_path: Path) -> Image.Image:
    """Load a frame as a PIL Image in RGB."""
    return Image.open(frame_path).convert("RGB")
