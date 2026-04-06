from pydantic import BaseModel


class Episode(BaseModel):
    episode_id: str  # e.g. "s01e01" or hash of file path
    file_path: str
    filename: str
    duration_sec: float
    season: int | None = None
    episode_number: int | None = None


class Scene(BaseModel):
    scene_id: str  # "{episode_id}_{scene_index}"
    episode_id: str
    scene_index: int
    start_sec: float
    end_sec: float
    duration_sec: float
    transcript: str = ""


class Frame(BaseModel):
    frame_id: str  # "{episode_id}_{frame_number}"
    episode_id: str
    scene_id: str
    frame_number: int
    timestamp_sec: float


class Face(BaseModel):
    face_id: str  # "{frame_id}_{face_index}"
    episode_id: str
    scene_id: str
    frame_id: str
    timestamp_sec: float
    bbox: list[float]  # [x1, y1, x2, y2]
    character_label: str = ""


class Transcript(BaseModel):
    transcript_id: str  # "{episode_id}_{segment_index}"
    episode_id: str
    scene_id: str
    start_sec: float
    end_sec: float
    text: str
