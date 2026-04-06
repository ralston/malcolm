import lancedb
import numpy as np
import pyarrow as pa
import structlog

from malcolm.config import settings

log = structlog.get_logger()

CLIP_DIM = 1024  # ViT-H-14-378-quickgelu (DFN5B)

EPISODES_SCHEMA = pa.schema([
    pa.field("episode_id", pa.utf8()),
    pa.field("show", pa.utf8()),
    pa.field("file_path", pa.utf8()),
    pa.field("filename", pa.utf8()),
    pa.field("duration_sec", pa.float64()),
    pa.field("season", pa.int32()),
    pa.field("episode_number", pa.int32()),
])

SCENES_SCHEMA = pa.schema([
    pa.field("scene_id", pa.utf8()),
    pa.field("episode_id", pa.utf8()),
    pa.field("scene_index", pa.int32()),
    pa.field("start_sec", pa.float64()),
    pa.field("end_sec", pa.float64()),
    pa.field("duration_sec", pa.float64()),
    pa.field("transcript", pa.utf8()),
    pa.field("caption", pa.utf8()),
    pa.field("vector", pa.list_(pa.float32(), CLIP_DIM)),
])

FRAMES_SCHEMA = pa.schema([
    pa.field("frame_id", pa.utf8()),
    pa.field("episode_id", pa.utf8()),
    pa.field("scene_id", pa.utf8()),
    pa.field("frame_number", pa.int32()),
    pa.field("timestamp_sec", pa.float64()),
    pa.field("vector", pa.list_(pa.float32(), CLIP_DIM)),
])

FACES_SCHEMA = pa.schema([
    pa.field("face_id", pa.utf8()),
    pa.field("episode_id", pa.utf8()),
    pa.field("scene_id", pa.utf8()),
    pa.field("frame_id", pa.utf8()),
    pa.field("timestamp_sec", pa.float64()),
    pa.field("bbox_x1", pa.float32()),
    pa.field("bbox_y1", pa.float32()),
    pa.field("bbox_x2", pa.float32()),
    pa.field("bbox_y2", pa.float32()),
    pa.field("character_label", pa.utf8()),
    pa.field("vector", pa.list_(pa.float32(), 512)),  # InsightFace embedding dim
])

TRANSCRIPTS_SCHEMA = pa.schema([
    pa.field("transcript_id", pa.utf8()),
    pa.field("episode_id", pa.utf8()),
    pa.field("scene_id", pa.utf8()),
    pa.field("start_sec", pa.float64()),
    pa.field("end_sec", pa.float64()),
    pa.field("text", pa.utf8()),
    pa.field("vector", pa.list_(pa.float32(), CLIP_DIM)),
])


class MalcolmDB:
    def __init__(self, db_path: str | None = None):
        path = db_path or str(settings.db_path)
        self.db = lancedb.connect(path)
        self._ensure_tables()

    def _ensure_tables(self):
        existing = set(self.db.table_names())
        if "episodes" not in existing:
            self.db.create_table("episodes", schema=EPISODES_SCHEMA)
        if "scenes" not in existing:
            self.db.create_table("scenes", schema=SCENES_SCHEMA)
        if "frames" not in existing:
            self.db.create_table("frames", schema=FRAMES_SCHEMA)
        if "faces" not in existing:
            self.db.create_table("faces", schema=FACES_SCHEMA)
        if "transcripts" not in existing:
            self.db.create_table("transcripts", schema=TRANSCRIPTS_SCHEMA)

    @property
    def episodes(self) -> lancedb.table.Table:
        return self.db.open_table("episodes")

    @property
    def scenes(self) -> lancedb.table.Table:
        return self.db.open_table("scenes")

    @property
    def frames(self) -> lancedb.table.Table:
        return self.db.open_table("frames")

    @property
    def faces(self) -> lancedb.table.Table:
        return self.db.open_table("faces")

    @property
    def transcripts(self) -> lancedb.table.Table:
        return self.db.open_table("transcripts")

    def add_episode(self, episode_id: str, file_path: str, filename: str,
                    duration_sec: float, show: str = "",
                    season: int = 0, episode_number: int = 0):
        self.episodes.add([{
            "episode_id": episode_id,
            "show": show,
            "file_path": file_path,
            "filename": filename,
            "duration_sec": duration_sec,
            "season": season,
            "episode_number": episode_number,
        }])
        log.info("added_episode", episode_id=episode_id, show=show, filename=filename)

    def add_scenes(self, records: list[dict]):
        if records:
            self.scenes.add(records)
            log.info("added_scenes", count=len(records))

    def add_frames(self, records: list[dict]):
        if records:
            self.frames.add(records)
            log.info("added_frames", count=len(records))

    def add_faces(self, records: list[dict]):
        if records:
            self.faces.add(records)
            log.info("added_faces", count=len(records))

    def add_transcripts(self, records: list[dict]):
        if records:
            self.transcripts.add(records)
            log.info("added_transcripts", count=len(records))

    def search_scenes(self, query_vector: np.ndarray, top_k: int = 10,
                      where: str | None = None) -> list[dict]:
        q = self.scenes.search(query_vector).limit(top_k)
        if where:
            q = q.where(where)
        return q.to_list()

    def search_frames(self, query_vector: np.ndarray, top_k: int = 10,
                      where: str | None = None) -> list[dict]:
        q = self.frames.search(query_vector).limit(top_k)
        if where:
            q = q.where(where)
        return q.to_list()

    def search_transcripts(self, query_vector: np.ndarray, top_k: int = 10,
                           where: str | None = None) -> list[dict]:
        q = self.transcripts.search(query_vector).limit(top_k)
        if where:
            q = q.where(where)
        return q.to_list()
