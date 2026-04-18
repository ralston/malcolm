import atexit
import hashlib
import os
import re
import signal
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import structlog
from PIL import Image
from tqdm import tqdm

from malcolm.config import settings
from malcolm.ingest.caption import caption_frames
from malcolm.ingest.embeddings import CLIPEmbedder
from malcolm.ingest.extract import extract_audio, extract_frames, get_duration, load_frame
from malcolm.ingest.faces import detect_faces
from malcolm.ingest.scenes import SceneBoundary, detect_scenes
from malcolm.ingest.transcribe import TranscriptSegment, transcribe
from malcolm.storage.db import MalcolmDB

log = structlog.get_logger()


def _get_memory_mb() -> dict[str, float]:
    """Get current process memory usage in MB."""
    import resource
    rusage = resource.getrusage(resource.RUSAGE_SELF)
    rss_mb = rusage.ru_maxrss / (1024 * 1024)  # macOS reports bytes
    return {"rss_mb": round(rss_mb, 1), "pid": os.getpid()}


def _reclaim_memory():
    """Force reclaim of Python + Metal/MPS memory. Call between episodes."""
    import gc
    gc.collect()
    try:
        import torch
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
    except Exception:
        pass
    try:
        import mlx.core as mx
        mx.clear_cache()
    except Exception:
        pass


def _install_crash_handlers():
    """Install handlers to log memory state on unexpected exit."""
    def _on_exit():
        mem = _get_memory_mb()
        log.warning("process_exit", **mem)

    def _on_sigterm(signum, frame):
        mem = _get_memory_mb()
        log.error("received_sigterm", signal=signum, **mem)
        raise SystemExit(1)

    atexit.register(_on_exit)
    signal.signal(signal.SIGTERM, _on_sigterm)


VIDEO_EXTENSIONS = {".mp4", ".mkv", ".avi", ".mov", ".webm", ".m4v"}


def make_episode_id(file_path: Path) -> str:
    """Generate a stable episode ID from file path."""
    return hashlib.sha256(str(file_path.resolve()).encode()).hexdigest()[:12]


def parse_show_info(file_path: Path, show_override: str | None = None) -> dict:
    """Parse show name, season, and episode number from file path."""
    filename = file_path.stem
    show = show_override or file_path.parent.name

    season = 0
    episode_number = 0

    m = re.search(r'[Ss](\d{1,2})[Ee](\d{1,2})', filename)
    if m:
        season = int(m.group(1))
        episode_number = int(m.group(2))
    else:
        m = re.search(r'(\d{1,2})x(\d{1,2})', filename)
        if m:
            season = int(m.group(1))
            episode_number = int(m.group(2))

    return {"show": show, "season": season, "episode_number": episode_number}


def assign_frames_to_scenes(
    frame_timestamps: list[float], scenes: list[SceneBoundary]
) -> dict[int, list[int]]:
    mapping: dict[int, list[int]] = {s.index: [] for s in scenes}
    scene_idx = 0
    for frame_idx, ts in enumerate(frame_timestamps):
        while scene_idx < len(scenes) - 1 and ts >= scenes[scene_idx].end_sec:
            scene_idx += 1
        if scene_idx < len(scenes):
            mapping[scenes[scene_idx].index].append(frame_idx)
    return mapping


def assign_transcripts_to_scenes(
    segments: list[TranscriptSegment], scenes: list[SceneBoundary]
) -> dict[int, list[int]]:
    mapping: dict[int, list[int]] = {s.index: [] for s in scenes}
    scene_idx = 0
    for seg_idx, seg in enumerate(segments):
        midpoint = (seg.start_sec + seg.end_sec) / 2
        while scene_idx < len(scenes) - 1 and midpoint >= scenes[scene_idx].end_sec:
            scene_idx += 1
        if scene_idx < len(scenes):
            mapping[scenes[scene_idx].index].append(seg_idx)
    return mapping


def _make_relative_path(video_path: Path, ingest_root: Path | None) -> str:
    """Store video path relative to the ingest root directory.

    If no root provided (single file ingest), stores absolute path.
    """
    if ingest_root:
        try:
            return str(video_path.resolve().relative_to(ingest_root.resolve()))
        except ValueError:
            pass
    return str(video_path.resolve())


def _build_frame_to_scene(frame_scene_map: dict[int, list[int]],
                          episode_id: str) -> dict[int, str]:
    result = {}
    for scene_index, frame_indices in frame_scene_map.items():
        sid = f"{episode_id}_{scene_index}"
        for fi in frame_indices:
            result[fi] = sid
    return result


# --- Pipelined ingest: split into CPU prep and GPU+index stages ---

@dataclass
class PrepResult:
    """Output of CPU-bound prep stage, input to GPU+index stage."""
    video_path: Path
    episode_id: str
    duration: float
    info: dict
    scenes: list[SceneBoundary]
    tmp_dir: Path
    frame_paths: list[Path]
    frame_timestamps: list[float]
    frame_scene_map: dict[int, list[int]]
    images: list[Image.Image]
    # Face detection results (CPU-bound, done during prep)
    face_detections: dict[int, list[dict]] = field(default_factory=dict)


def _prep_episode(video_path: Path, show: str | None = None) -> PrepResult:
    """CPU-bound stage: extract frames, detect scenes, detect faces, transcribe.

    This can run on CPU while the GPU is busy embedding the previous episode.
    """
    episode_id = make_episode_id(video_path)
    duration = get_duration(video_path)
    info = parse_show_info(video_path, show_override=show)

    log.info("prep_start", file=video_path.name, episode_id=episode_id,
             show=info["show"], season=info["season"], episode=info["episode_number"])
    timings: dict[str, float] = {}
    t0 = time.monotonic()

    # Detect scenes
    t = time.monotonic()
    scenes = detect_scenes(video_path)
    if not scenes:
        scenes = [SceneBoundary(index=0, start_sec=0.0, end_sec=duration)]
    timings["scenes"] = time.monotonic() - t

    # Extract frames
    t = time.monotonic()
    tmp_dir = settings.extract_dir / episode_id
    frame_paths = extract_frames(video_path, tmp_dir, fps=settings.fps)
    frame_timestamps = [i / settings.fps for i in range(len(frame_paths))]
    frame_scene_map = assign_frames_to_scenes(frame_timestamps, scenes)
    images = [load_frame(p) for p in frame_paths]
    timings["frames"] = time.monotonic() - t

    # Detect faces (CPU-bound via ONNX)
    t = time.monotonic()
    face_sample_interval = 3
    sampled_indices = list(range(0, len(images), face_sample_interval))

    face_detections: dict[int, list[dict]] = {}
    for fi in sampled_indices:
        faces = detect_faces(images[fi])
        if faces:
            face_detections[fi] = faces
    timings["faces"] = time.monotonic() - t

    # Extract audio (CPU-bound ffmpeg) — but transcription moves to main thread
    # because parakeet uses MLX (Metal GPU)
    t = time.monotonic()
    audio_path = tmp_dir / "audio.wav"
    extract_audio(video_path, audio_path)
    timings["audio_extract"] = time.monotonic() - t

    timings["total_prep"] = time.monotonic() - t0
    timing_str = " | ".join(f"{k}={v:.1f}s" for k, v in timings.items())
    log.info("prep_complete", file=video_path.name, episode_id=episode_id,
             scenes=len(scenes), frames=len(frame_paths),
             faces=len(face_detections), timings=timing_str)

    return PrepResult(
        video_path=video_path, episode_id=episode_id, duration=duration, info=info,
        scenes=scenes, tmp_dir=tmp_dir, frame_paths=frame_paths,
        frame_timestamps=frame_timestamps, frame_scene_map=frame_scene_map,
        images=images, face_detections=face_detections,
    )


def _embed_and_index(prep: PrepResult, db: MalcolmDB, embedder: CLIPEmbedder,
                     ingest_root: Path | None = None) -> str:
    """GPU+index stage: compute CLIP embeddings, build records, write to DB."""
    episode_id = prep.episode_id

    log.info("embed_start", file=prep.video_path.name, episode_id=episode_id)
    timings: dict[str, float] = {}
    t0 = time.monotonic()

    # Transcribe audio (parakeet uses MLX/Metal — must be on main thread)
    t = time.monotonic()
    audio_path = prep.tmp_dir / "audio.wav"
    transcript_segments = transcribe(audio_path)
    timings["transcribe"] = time.monotonic() - t

    # VLM scene captions (runs on Metal via MLX — must be on main thread)
    t = time.monotonic()
    scene_captions: dict[int, str] = {}
    if settings.captions_enabled:
        for scene in prep.scenes:
            scene_frame_indices = prep.frame_scene_map.get(scene.index, [])
            if not scene_frame_indices:
                continue
            scene_frame_paths = [prep.frame_paths[fi] for fi in scene_frame_indices]
            captions = caption_frames(scene_frame_paths,
                                      max_per_scene=settings.captions_per_scene)
            if captions:
                scene_captions[scene.index] = " ".join(captions)
    timings["captions"] = time.monotonic() - t

    # Compute CLIP embeddings (GPU)
    t = time.monotonic()
    frame_embeddings = embedder.embed_images(prep.images)
    timings["clip_embed"] = time.monotonic() - t

    # Build frame + scene records
    frame_records = []
    scene_records = []

    for scene in prep.scenes:
        scene_id = f"{episode_id}_{scene.index}"
        scene_frame_indices = prep.frame_scene_map.get(scene.index, [])

        for fi in scene_frame_indices:
            frame_records.append({
                "frame_id": f"{episode_id}_{fi}",
                "episode_id": episode_id,
                "scene_id": scene_id,
                "frame_number": fi,
                "timestamp_sec": prep.frame_timestamps[fi],
                "vector": frame_embeddings[fi].tolist(),
            })

        if scene_frame_indices:
            scene_vectors = frame_embeddings[scene_frame_indices]
            scene_vector = np.mean(scene_vectors, axis=0)
            scene_vector = scene_vector / np.linalg.norm(scene_vector)
        else:
            scene_vector = np.zeros(frame_embeddings.shape[1], dtype=np.float32)

        scene_records.append({
            "scene_id": scene_id, "episode_id": episode_id,
            "scene_index": scene.index, "start_sec": scene.start_sec,
            "end_sec": scene.end_sec, "duration_sec": scene.duration_sec,
            "transcript": "",
            "caption": scene_captions.get(scene.index, ""),
            "vector": scene_vector.tolist(),
        })

    db.add_frames(frame_records)
    db.add_scenes(scene_records)

    # Build face records from prep results
    frame_to_scene = _build_frame_to_scene(prep.frame_scene_map, episode_id)
    face_records = []
    for fi, faces in prep.face_detections.items():
        scene_id = frame_to_scene.get(fi, f"{episode_id}_0")
        for face_idx, face in enumerate(faces):
            bbox = face["bbox"]
            face_records.append({
                "face_id": f"{episode_id}_{fi}_{face_idx}",
                "episode_id": episode_id, "scene_id": scene_id,
                "frame_id": f"{episode_id}_{fi}",
                "timestamp_sec": prep.frame_timestamps[fi],
                "bbox_x1": bbox[0], "bbox_y1": bbox[1],
                "bbox_x2": bbox[2], "bbox_y2": bbox[3],
                "character_label": "",
                "vector": face["embedding"].tolist(),
            })
    db.add_faces(face_records)

    # Embed transcript text (GPU) and build records
    t = time.monotonic()
    transcript_texts = [seg.text for seg in transcript_segments]
    if transcript_texts:
        transcript_embeddings = embedder.embed_texts(transcript_texts)
    else:
        transcript_embeddings = np.empty((0, frame_embeddings.shape[1]), dtype=np.float32)

    transcript_scene_map = assign_transcripts_to_scenes(transcript_segments, prep.scenes)
    transcript_records = []
    for scene in prep.scenes:
        scene_id = f"{episode_id}_{scene.index}"
        seg_indices = transcript_scene_map.get(scene.index, [])
        for si in seg_indices:
            seg = transcript_segments[si]
            transcript_records.append({
                "transcript_id": f"{episode_id}_{si}",
                "episode_id": episode_id, "scene_id": scene_id,
                "start_sec": seg.start_sec, "end_sec": seg.end_sec,
                "text": seg.text,
                "vector": transcript_embeddings[si].tolist(),
            })
    db.add_transcripts(transcript_records)
    timings["transcript_embed"] = time.monotonic() - t

    # Register episode last — marks it as complete so partial ingests get retried
    db.add_episode(
        episode_id=episode_id,
        file_path=_make_relative_path(prep.video_path, ingest_root),
        filename=prep.video_path.name,
        duration_sec=prep.duration,
        show=prep.info["show"],
        season=prep.info["season"],
        episode_number=prep.info["episode_number"],
    )

    # Clean up temp files
    shutil.rmtree(prep.tmp_dir, ignore_errors=True)

    timings["total_embed"] = time.monotonic() - t0
    timing_str = " | ".join(f"{k}={v:.1f}s" for k, v in timings.items())
    mem = _get_memory_mb()
    log.info("ingest_complete", episode_id=episode_id, scenes=len(scene_records),
             frames=len(frame_records), faces=len(face_records),
             transcripts=len(transcript_records), timings=timing_str, **mem)
    return episode_id


# --- Public API ---

def ingest_episode(video_path: Path, db: MalcolmDB, embedder: CLIPEmbedder,
                   show: str | None = None, ingest_root: Path | None = None) -> str:
    """Ingest a single episode (non-pipelined). Returns episode_id."""
    prep = _prep_episode(video_path, show=show)
    return _embed_and_index(prep, db, embedder, ingest_root=ingest_root)


def _get_existing_episode_ids(db: MalcolmDB) -> set[str]:
    try:
        df = db.episodes.to_pandas()
        return set(df["episode_id"].tolist())
    except Exception:
        return set()


def ingest_directory(directory: Path, db: MalcolmDB, embedder: CLIPEmbedder,
                     show: str | None = None, force: bool = False) -> list[str]:
    """Ingest all video files in a directory with pipelined CPU/GPU overlap.

    While the GPU is embedding episode N, CPU preps episode N+1
    (frame extraction, scene detection, face detection, transcription).
    """
    _install_crash_handlers()

    video_files = sorted(
        p for p in directory.rglob("*")
        if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS and not p.name.startswith(".")
    )

    if not video_files:
        log.warning("no_videos_found", directory=str(directory))
        return []

    existing = set() if force else _get_existing_episode_ids(db)

    to_ingest = []
    for vf in video_files:
        eid = make_episode_id(vf)
        if eid in existing:
            log.info("skipping_existing", file=vf.name, episode_id=eid)
        else:
            to_ingest.append(vf)

    log.info("found_videos", total=len(video_files), new=len(to_ingest),
             skipped=len(video_files) - len(to_ingest), directory=str(directory))

    if not to_ingest:
        log.info("nothing_to_ingest")
        return []

    # Progress bar for the whole directory
    pbar = tqdm(total=len(to_ingest), desc="Ingesting episodes", unit="ep")

    # Single episode — no pipelining needed
    if len(to_ingest) == 1:
        eid = ingest_episode(to_ingest[0], db, embedder, show=show, ingest_root=directory)
        pbar.update(1)
        pbar.close()
        return [eid]

    # Pipelined: run multiple CPU preps in parallel so the GPU never waits.
    # CPU stages (frames, scenes, faces, whisper, captions) run in a thread pool.
    # GPU stage (CLIP embed + DB write) runs on main thread, consuming results as they arrive.
    import queue

    prep_workers = min(1, len(to_ingest))
    # Bounded queue: holds prepped episodes waiting for GPU. Limits memory to
    # at most prep_workers episodes of frames in RAM at once.
    prep_queue: queue.Queue[PrepResult | Exception] = queue.Queue(maxsize=prep_workers)
    episode_ids: list[str] = []

    def _prep_worker(video_path: Path, show_name: str | None):
        try:
            result = _prep_episode(video_path, show=show_name)
            prep_queue.put(result)  # blocks if queue is full (backpressure)
        except Exception as e:
            log.error("prep_failed", file=video_path.name, error=str(e))
            prep_queue.put(e)

    with ThreadPoolExecutor(max_workers=prep_workers, thread_name_prefix="prep") as executor:
        # Submit ALL prep jobs upfront. ThreadPoolExecutor queues them internally
        # and runs max_workers at a time. The bounded prep_queue provides backpressure
        # so completed preps don't pile up in memory.
        for vf in to_ingest:
            executor.submit(_prep_worker, vf, show)

        # Consume results as they arrive — GPU processes one at a time
        for _ in range(len(to_ingest)):
            result = prep_queue.get()

            if isinstance(result, Exception):
                pbar.update(1)
                continue

            prep = result
            pbar.set_description(f"Embedding {prep.video_path.name}")
            try:
                eid = _embed_and_index(prep, db, embedder, ingest_root=directory)
                episode_ids.append(eid)
            except Exception:
                log.exception("embed_failed", file=prep.video_path.name,
                              episode_id=prep.episode_id)

            prep.images.clear()
            del prep, result
            _reclaim_memory()
            pbar.update(1)

    pbar.close()
    return episode_ids
