from dataclasses import dataclass
from pathlib import Path

import structlog
from scenedetect import ContentDetector, detect

from malcolm.config import settings

log = structlog.get_logger()


@dataclass
class SceneBoundary:
    index: int
    start_sec: float
    end_sec: float

    @property
    def duration_sec(self) -> float:
        return self.end_sec - self.start_sec


def detect_scenes(video_path: Path, threshold: float | None = None) -> list[SceneBoundary]:
    """Detect scene boundaries in a video using PySceneDetect's ContentDetector.

    Returns a list of SceneBoundary objects with start/end timestamps.
    """
    threshold = threshold or settings.scene_threshold

    min_scene_len_sec = settings.scene_min_len_sec

    scene_list = detect(
        str(video_path),
        ContentDetector(threshold=threshold, min_scene_len=round(min_scene_len_sec * 25)),
    )

    # Merge short scenes into their predecessor
    merged: list[tuple] = []
    for start, end in scene_list:
        if merged and (end.get_seconds() - start.get_seconds()) < min_scene_len_sec:
            prev_start, _ = merged[-1]
            merged[-1] = (prev_start, end)
        else:
            merged.append((start, end))

    scenes = [
        SceneBoundary(
            index=i,
            start_sec=start.get_seconds(),
            end_sec=end.get_seconds(),
        )
        for i, (start, end) in enumerate(merged)
    ]

    log.info("detected_scenes", video=video_path.name, count=len(scenes), threshold=threshold)
    return scenes
