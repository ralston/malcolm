import asyncio
import io
from pathlib import Path

from fastapi import FastAPI, Query
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from fastapi.responses import JSONResponse
from pydantic import BaseModel

from malcolm.config import settings
from malcolm.ingest.embeddings import CLIPEmbedder
from malcolm.ingest.extract import extract_clip
from malcolm.labeling.cluster import (
    assign_label, cluster_faces, get_cluster_representatives, split_cluster,
)
from malcolm.search.engine import SearchEngine, SearchResult
from malcolm.storage.db import MalcolmDB

from starlette.background import BackgroundTask

app = FastAPI(title="malcolm")


def _cleanup_task(path: Path) -> BackgroundTask:
    """Return a background task that deletes a temp file after response is sent."""
    return BackgroundTask(lambda: path.unlink(missing_ok=True))

_db: MalcolmDB | None = None
_embedder: CLIPEmbedder | None = None
_engine: SearchEngine | None = None


def get_db() -> MalcolmDB:
    global _db
    if _db is None:
        _db = MalcolmDB()
    return _db


def get_embedder() -> CLIPEmbedder:
    global _embedder
    if _embedder is None:
        _embedder = CLIPEmbedder()
    return _embedder


def get_engine() -> SearchEngine:
    global _engine
    if _engine is None:
        _engine = SearchEngine(get_db(), get_embedder())
    return _engine


def _resolve_media_path(db_path: str) -> str:
    """Resolve a file path from the DB, prepending media_root if needed."""
    if settings.media_root and not Path(db_path).is_absolute():
        return str(Path(settings.media_root) / db_path)
    return db_path


# Serve static files
static_dir = Path(__file__).parent / "static"
static_dir.mkdir(exist_ok=True)
app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")


@app.get("/", response_class=HTMLResponse)
async def index():
    index_path = static_dir / "index.html"
    return index_path.read_text()


def _get_show_episode_ids(show: str) -> set[str] | None:
    """Return episode IDs for a show, or None if no filter."""
    if not show:
        return None
    db = get_db()
    df = db.episodes.to_pandas()
    return set(df[df["show"] == show]["episode_id"])


@app.get("/api/shows")
async def list_shows() -> list[str]:
    """List all ingested show names."""
    db = get_db()
    try:
        df = db.episodes.to_pandas()
        return sorted(df["show"].unique().tolist())
    except Exception:
        return []


@app.get("/api/search")
async def search(
    q: str = Query(..., description="Search query"),
    top_k: int = Query(10, description="Number of results"),
    dialogue: bool = Query(False, description="Dialogue-only search"),
    characters: str = Query("", description="Comma-separated character names to filter by"),
    show: str = Query("", description="Filter to a specific show"),
) -> list[dict]:
    engine = get_engine()
    char_list = [c.strip() for c in characters.split(",") if c.strip()] if characters else None
    # Fetch more results if filtering by show, then filter down
    fetch_k = top_k * 3 if show else top_k
    results = engine.search(q, top_k=fetch_k, dialogue=dialogue, characters=char_list)
    if show:
        show_eps = _get_show_episode_ids(show)
        if show_eps is not None:
            results = [r for r in results if r.episode_id in show_eps][:top_k]
    return [
        {
            "scene_id": r.scene_id,
            "episode_id": r.episode_id,
            "episode_path": r.episode_path,
            "episode_name": Path(r.episode_path).stem if r.episode_path else r.episode_id,
            "start_sec": r.start_sec,
            "end_sec": r.end_sec,
            "timecode_start": r.timecode_start,
            "timecode_end": r.timecode_end,
            "score": round(r.score, 4),
            "transcript_snippet": r.transcript_snippet,
            "caption": r.caption,
            "best_frame_sec": r.best_frame_sec,
        }
        for r in results
    ]


@app.get("/api/search/clips")
async def search_clips(
    q: str = Query(..., description="Search query"),
    top_k: int = Query(20, description="Number of results"),
    characters: str = Query("", description="Comma-separated character names"),
    show: str = Query("", description="Filter to a specific show"),
    dialogue: bool = Query(False, description="Search dialogue/transcripts"),
) -> list[dict]:
    """Frame-level clip search — returns individual moments, not grouped by scene."""
    engine = get_engine()
    char_list = [c.strip() for c in characters.split(",") if c.strip()] if characters else None
    fetch_k = top_k * 3 if show else top_k
    results = engine.search_clips(q, top_k=fetch_k, characters=char_list, dialogue=dialogue)
    if show:
        show_eps = _get_show_episode_ids(show)
        if show_eps is not None:
            results = [r for r in results if r.episode_id in show_eps][:top_k]
    return [
        {
            "frame_id": r.frame_id,
            "episode_id": r.episode_id,
            "episode_path": r.episode_path,
            "episode_name": Path(r.episode_path).stem if r.episode_path else r.episode_id,
            "scene_id": r.scene_id,
            "timestamp_sec": r.timestamp_sec,
            "timecode": r.timecode,
            "score": round(r.score, 4),
        }
        for r in results
    ]


@app.get("/api/export")
async def export_clip(
    episode_id: str = Query(...),
    start: float = Query(..., description="Start time in seconds"),
    end: float = Query(..., description="End time in seconds"),
):
    """Export a custom clip with user-defined start/end times. Returns browser-playable MP4."""
    import tempfile

    db = get_db()
    episodes_df = db.episodes.to_pandas()
    ep_row = episodes_df[episodes_df["episode_id"] == episode_id]
    if ep_row.empty:
        return StreamingResponse(io.BytesIO(b""), status_code=404)

    episode_path = Path(_resolve_media_path(ep_row.iloc[0]["file_path"]))
    tmp_path = Path(tempfile.mktemp(suffix=".mp4"))

    await asyncio.to_thread(extract_clip, episode_path, start, end, tmp_path, browser_compat=True)

    return FileResponse(tmp_path, media_type="video/mp4",
                        background=_cleanup_task(tmp_path))


@app.get("/api/frame")
async def frame_thumbnail(
    episode_id: str = Query(...),
    t: float = Query(..., description="Timestamp in seconds"),
):
    """Return a JPEG frame at an exact timestamp from an episode."""
    import subprocess
    import tempfile

    db = get_db()
    episodes_df = db.episodes.to_pandas()
    ep_row = episodes_df[episodes_df["episode_id"] == episode_id]
    if ep_row.empty:
        return StreamingResponse(io.BytesIO(b""), status_code=404)

    episode_path = _resolve_media_path(ep_row.iloc[0]["file_path"])

    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
        tmp_path = tmp.name

    def _do_frame():
        subprocess.run(
            [
                "ffmpeg", "-ss", str(t),
                "-i", episode_path,
                "-vframes", "1",
                "-vf", "scale=320:-1",
                "-q:v", "4",
                "-y", tmp_path,
            ],
            capture_output=True, check=True,
        )
        data = Path(tmp_path).read_bytes()
        Path(tmp_path).unlink(missing_ok=True)
        return data

    img_bytes = await asyncio.to_thread(_do_frame)
    return StreamingResponse(io.BytesIO(img_bytes), media_type="image/jpeg")


@app.get("/api/thumbnail/{scene_id}")
async def thumbnail(scene_id: str, t: float | None = None):
    """Return a JPEG thumbnail. Uses timestamp t if provided, otherwise scene midpoint."""
    import subprocess
    import tempfile

    db = get_db()

    scenes_df = db.scenes.to_pandas()
    row = scenes_df[scenes_df["scene_id"] == scene_id]
    if row.empty:
        return StreamingResponse(io.BytesIO(b""), status_code=404)

    scene = row.iloc[0]
    episode_id = scene["episode_id"]

    episodes_df = db.episodes.to_pandas()
    ep_row = episodes_df[episodes_df["episode_id"] == episode_id]
    if ep_row.empty:
        return StreamingResponse(io.BytesIO(b""), status_code=404)

    episode_path = _resolve_media_path(ep_row.iloc[0]["file_path"])
    mid_sec = t if t is not None else (scene["start_sec"] + scene["end_sec"]) / 2

    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
        tmp_path = tmp.name

    def _do_thumb():
        subprocess.run(
            [
                "ffmpeg", "-ss", str(mid_sec),
                "-i", episode_path,
                "-vframes", "1",
                "-vf", "scale=320:-1",
                "-q:v", "4",
                "-y", tmp_path,
            ],
            capture_output=True, check=True,
        )
        data = Path(tmp_path).read_bytes()
        Path(tmp_path).unlink(missing_ok=True)
        return data

    img_bytes = await asyncio.to_thread(_do_thumb)

    return StreamingResponse(io.BytesIO(img_bytes), media_type="image/jpeg")


@app.get("/api/clip/{scene_id}")
async def clip(scene_id: str):
    """Stream the video clip for a scene, extracted on-the-fly."""
    import tempfile

    db = get_db()

    scenes_df = db.scenes.to_pandas()
    row = scenes_df[scenes_df["scene_id"] == scene_id]
    if row.empty:
        return StreamingResponse(io.BytesIO(b""), status_code=404)

    scene = row.iloc[0]
    episode_id = scene["episode_id"]

    episodes_df = db.episodes.to_pandas()
    ep_row = episodes_df[episodes_df["episode_id"] == episode_id]
    if ep_row.empty:
        return StreamingResponse(io.BytesIO(b""), status_code=404)

    episode_path = Path(_resolve_media_path(ep_row.iloc[0]["file_path"]))
    tmp_path = Path(tempfile.mktemp(suffix=".mp4"))

    await asyncio.to_thread(extract_clip, episode_path, scene["start_sec"], scene["end_sec"], tmp_path, browser_compat=True)

    return FileResponse(tmp_path, media_type="video/mp4",
                        background=_cleanup_task(tmp_path))


@app.get("/api/episodes")
async def list_episodes() -> list[dict]:
    """List all ingested episodes."""
    db = get_db()
    try:
        df = db.episodes.to_pandas()
        return df.to_dict(orient="records")
    except Exception:
        return []


# --- Face labeling ---

# Cache clusters in memory so we can label them across requests
_clusters: dict[int, list[str]] | None = None


@app.post("/api/faces/cluster")
async def run_clustering(eps: float = Query(0.6), min_samples: int = Query(3)):
    """Run face clustering on all unlabeled faces."""
    global _clusters
    db = get_db()
    _clusters = cluster_faces(db, eps=eps, min_samples=min_samples)
    reps = get_cluster_representatives(db, _clusters)
    return reps


@app.get("/api/faces/clusters")
async def get_clusters():
    """Get current cluster representatives (must run /api/faces/cluster first)."""
    global _clusters
    if _clusters is None:
        return JSONResponse({"error": "Run clustering first via POST /api/faces/cluster"}, 400)
    db = get_db()
    reps = get_cluster_representatives(db, _clusters)
    return reps


@app.get("/api/faces/crop/{face_id}")
async def face_crop(face_id: str):
    """Return a cropped face image for a given face_id."""
    import subprocess
    import tempfile

    from malcolm.ingest.faces import extract_face_crop

    db = get_db()
    faces_df = db.faces.to_pandas()
    row = faces_df[faces_df["face_id"] == face_id]
    if row.empty:
        return StreamingResponse(io.BytesIO(b""), status_code=404)

    face = row.iloc[0]
    episode_id = face["episode_id"]

    episodes_df = db.episodes.to_pandas()
    ep_row = episodes_df[episodes_df["episode_id"] == episode_id]
    if ep_row.empty:
        return StreamingResponse(io.BytesIO(b""), status_code=404)

    episode_path = _resolve_media_path(ep_row.iloc[0]["file_path"])

    # Extract the frame
    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
        tmp_path = tmp.name

    def _do_crop():
        subprocess.run(
            [
                "ffmpeg", "-ss", str(face["timestamp_sec"]),
                "-i", episode_path,
                "-vframes", "1",
                "-q:v", "2",
                "-y", tmp_path,
            ],
            capture_output=True, check=True,
        )

        from PIL import Image
        img = Image.open(tmp_path).convert("RGB")
        Path(tmp_path).unlink(missing_ok=True)

        bbox = [face["bbox_x1"], face["bbox_y1"], face["bbox_x2"], face["bbox_y2"]]
        cropped = extract_face_crop(img, bbox)

        buf = io.BytesIO()
        cropped.save(buf, format="JPEG", quality=90)
        buf.seek(0)
        return buf

    buf = await asyncio.to_thread(_do_crop)
    return StreamingResponse(buf, media_type="image/jpeg")


class LabelRequest(BaseModel):
    cluster_id: int
    label: str


@app.post("/api/faces/label")
async def label_cluster(req: LabelRequest):
    """Assign a character name to a face cluster."""
    global _clusters
    if _clusters is None:
        return JSONResponse({"error": "Run clustering first"}, 400)

    db = get_db()
    assign_label(db, _clusters, req.cluster_id, req.label)
    return {"ok": True, "cluster_id": req.cluster_id, "label": req.label}


class SplitRequest(BaseModel):
    cluster_id: int
    eps: float = 0.4


@app.post("/api/faces/split")
async def split_face_cluster(req: SplitRequest):
    """Split a cluster into sub-clusters with tighter matching."""
    global _clusters
    if _clusters is None:
        return JSONResponse({"error": "Run clustering first"}, 400)

    db = get_db()
    new_clusters = split_cluster(db, _clusters, req.cluster_id, eps=req.eps)

    if not new_clusters:
        return {"ok": False, "message": f"Could not split further at eps={req.eps}. Try a lower value."}

    # Return updated representatives for the new sub-clusters
    reps = get_cluster_representatives(db, new_clusters)
    return {"ok": True, "new_clusters": reps}


@app.get("/api/faces/characters")
async def list_characters() -> list[dict]:
    """List all labeled characters and their face counts."""
    db = get_db()
    faces_df = db.faces.to_pandas()
    labeled = faces_df[faces_df["character_label"] != ""]
    if labeled.empty:
        return []
    counts = labeled.groupby("character_label").size().reset_index(name="count")
    return counts.to_dict(orient="records")
