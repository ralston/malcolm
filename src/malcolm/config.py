from pathlib import Path

from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    model_config = {"env_prefix": "MALCOLM_"}

    # Storage
    db_path: Path = Path("~/.malcolm/db").expanduser()
    extract_dir: Path = Path("~/.malcolm/tmp").expanduser()
    media_root: str = ""  # base path prepended to relative file paths at serve time

    # OpenCLIP (DFN5B — Apple's Data Filtering Networks, ~7% better retrieval than ViT-L-14)
    clip_model: str = "ViT-H-14-378-quickgelu"
    clip_pretrained: str = "dfn5b"
    clip_batch_size: int = 16

    # Search tuning
    dialogue_boost: float = 0.5  # weight for dialogue matches in hybrid search

    # VLM captions
    captions_enabled: bool = True
    captions_per_scene: int = 1  # keyframes to caption per scene

    # Scene detection
    scene_threshold: float = 40.0  # PySceneDetect ContentDetector threshold (higher = fewer scenes)
    scene_min_len_sec: float = 10.0  # minimum scene length in seconds

    # Frame extraction
    fps: float = 0.5  # frames per second to sample

    # Search
    default_top_k: int = 10


settings = Settings()
