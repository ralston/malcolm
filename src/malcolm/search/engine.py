from dataclasses import dataclass
from pathlib import Path

import numpy as np
import structlog

from malcolm.config import settings
from malcolm.ingest.embeddings import CLIPEmbedder
from malcolm.storage.db import MalcolmDB

log = structlog.get_logger()


def _fmt_timecode(sec: float) -> str:
    m, s = divmod(int(sec), 60)
    h, m = divmod(m, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


@dataclass
class SearchResult:
    scene_id: str
    episode_id: str
    episode_path: str
    start_sec: float
    end_sec: float
    score: float
    transcript_snippet: str = ""
    caption: str = ""
    best_frame_sec: float = 0.0

    @property
    def timecode_start(self) -> str:
        return _fmt_timecode(self.start_sec)

    @property
    def timecode_end(self) -> str:
        return _fmt_timecode(self.end_sec)


@dataclass
class ClipResult:
    """A single frame-level match — represents a specific moment, not a whole scene."""
    frame_id: str
    episode_id: str
    episode_path: str
    scene_id: str
    timestamp_sec: float
    score: float

    @property
    def timecode(self) -> str:
        return _fmt_timecode(self.timestamp_sec)


class SearchEngine:
    def __init__(self, db: MalcolmDB, embedder: CLIPEmbedder):
        self.db = db
        self.embedder = embedder

    def search(self, query: str, top_k: int | None = None,
               dialogue: bool = False,
               characters: list[str] | None = None) -> list[SearchResult]:
        top_k = top_k or settings.default_top_k
        query_vector = self.embedder.embed_text(query)

        if dialogue:
            results = self._search_dialogue(query_vector, top_k * (3 if characters else 1))
            if characters:
                allowed = self._get_character_scenes(characters)
                results = [r for r in results if r.scene_id in allowed][:top_k]
            return results

        if characters:
            return self._search_with_characters(query_vector, characters, top_k,
                                                query_text=query)

        return self._search_hybrid(query_vector, top_k)

    def _search_hybrid(self, query_vector: np.ndarray, top_k: int) -> list[SearchResult]:
        """Frame-level visual search grouped by scene, boosted by dialogue matches."""
        episode_paths = self._get_episode_paths()
        scene_lookup = self._get_scene_lookup()

        # 1. Frame-level search — find the best individual frames
        frame_results = self.db.search_frames(query_vector, top_k=top_k * 20)

        # 2. Group by scene, use mean of top-3 frame scores (not just best)
        scene_frame_scores: dict[str, list[float]] = {}
        scene_best_frame: dict[str, float] = {}  # scene_id -> best frame timestamp
        scene_best_score: dict[str, float] = {}

        for fr in frame_results:
            sid = fr["scene_id"]
            frame_score = 1.0 / (1.0 + fr.get("_distance", 0))

            scene_frame_scores.setdefault(sid, []).append(frame_score)

            if sid not in scene_best_score or frame_score > scene_best_score[sid]:
                scene_best_score[sid] = frame_score
                scene_best_frame[sid] = fr["timestamp_sec"]

        # Mean of top-3 frames per scene — captures more of the scene
        scene_scores: dict[str, float] = {}
        for sid, scores in scene_frame_scores.items():
            top3 = sorted(scores, reverse=True)[:3]
            scene_scores[sid] = sum(top3) / len(top3)

        # 3. Dialogue boost — search transcripts and boost matching scenes
        dialogue_boost = settings.dialogue_boost
        transcript_results = self.db.search_transcripts(query_vector, top_k=top_k * 5)
        scene_transcripts: dict[str, str] = {}

        for tr in transcript_results:
            sid = tr["scene_id"]
            dialogue_score = 1.0 / (1.0 + tr.get("_distance", 0))

            if sid in scene_scores:
                scene_scores[sid] += dialogue_score * dialogue_boost
            else:
                scene_scores[sid] = dialogue_score * (dialogue_boost + 0.2)

            if sid not in scene_transcripts:
                scene_transcripts[sid] = tr.get("text", "")

        # 4. Rank and build results
        ranked = sorted(scene_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]

        results = []
        for scene_id, score in ranked:
            scene = scene_lookup.get(scene_id)
            if not scene:
                continue

            episode_id = scene["episode_id"]
            results.append(SearchResult(
                scene_id=scene_id,
                episode_id=episode_id,
                episode_path=episode_paths.get(episode_id, ""),
                start_sec=scene["start_sec"],
                end_sec=scene["end_sec"],
                score=score,
                transcript_snippet=scene_transcripts.get(scene_id, "")[:200],
                caption=scene.get("caption", ""),
                best_frame_sec=scene_best_frame.get(scene_id, scene["start_sec"]),
            ))

        return results

    def _search_with_characters(self, query_vector: np.ndarray,
                                characters: list[str], top_k: int,
                                query_text: str = "") -> list[SearchResult]:
        """Search filtered to scenes containing specified characters.

        If the query is just a character name, ranks by face frequency.
        If there's a descriptive query too, combines face filtering with CLIP ranking.
        Thumbnails always show a frame where the character was detected.
        """
        episode_paths = self._get_episode_paths()
        scene_lookup = self._get_scene_lookup()

        faces_df = self.db.faces.to_pandas()
        labeled = faces_df[faces_df["character_label"] != ""]

        if labeled.empty:
            log.warning("no_labeled_faces")
            return self._search_hybrid(query_vector, top_k)

        # For each character, get scene_ids they appear in
        scene_sets = []
        char_faces_in_scene: dict[str, list[float]] = {}  # scene_id -> [timestamps of character faces]

        for char in characters:
            char_mask = labeled["character_label"].str.lower() == char.lower()
            char_rows = labeled[char_mask]
            char_scenes = set(char_rows["scene_id"])
            scene_sets.append(char_scenes)

            # Track face timestamps per scene for thumbnail selection
            for _, row in char_rows.iterrows():
                char_faces_in_scene.setdefault(row["scene_id"], []).append(row["timestamp_sec"])

        # Intersect: scenes with ALL requested characters
        if scene_sets:
            matching_scenes = scene_sets[0]
            for s in scene_sets[1:]:
                matching_scenes &= s
        else:
            matching_scenes = set()

        if not matching_scenes:
            log.info("no_scenes_with_all_characters", characters=characters)
            return []

        # Determine if query is purely a character name or has descriptive content
        query_is_just_name = query_text.strip().lower() in [c.lower() for c in characters]

        if query_is_just_name:
            # Rank by face frequency in scene (more detections = more screen time)
            scene_face_counts = labeled[labeled["scene_id"].isin(matching_scenes)] \
                .groupby("scene_id").size().to_dict()

            ranked_scenes = sorted(
                matching_scenes,
                key=lambda sid: scene_face_counts.get(sid, 0),
                reverse=True,
            )[:top_k]

            results = []
            for scene_id in ranked_scenes:
                scene = scene_lookup.get(scene_id)
                if not scene:
                    continue
                episode_id = scene["episode_id"]
                face_ts = char_faces_in_scene.get(scene_id, [])
                # Pick middle face timestamp for thumbnail
                best_ts = sorted(face_ts)[len(face_ts) // 2] if face_ts else scene["start_sec"]

                results.append(SearchResult(
                    scene_id=scene_id,
                    episode_id=episode_id,
                    episode_path=episode_paths.get(episode_id, ""),
                    start_sec=scene["start_sec"],
                    end_sec=scene["end_sec"],
                    score=scene_face_counts.get(scene_id, 0),
                    best_frame_sec=best_ts,
                ))
            return results

        # Descriptive query: CLIP-rank frames within matching scenes
        frame_results = self.db.search_frames(query_vector, top_k=top_k * 20)

        scene_scores: dict[str, float] = {}
        scene_best_clip_frame: dict[str, float] = {}

        for fr in frame_results:
            sid = fr["scene_id"]
            if sid not in matching_scenes:
                continue
            frame_score = 1.0 / (1.0 + fr.get("_distance", 0))
            if sid not in scene_scores or frame_score > scene_scores[sid]:
                scene_scores[sid] = frame_score
                scene_best_clip_frame[sid] = fr["timestamp_sec"]

        # Also include matching scenes that CLIP didn't rank high
        for sid in matching_scenes:
            if sid not in scene_scores:
                scene_scores[sid] = 0.01

        ranked = sorted(scene_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]

        results = []
        for scene_id, score in ranked:
            scene = scene_lookup.get(scene_id)
            if not scene:
                continue
            episode_id = scene["episode_id"]

            # Prefer a face timestamp for thumbnail, fall back to CLIP best frame
            face_ts = char_faces_in_scene.get(scene_id, [])
            best_ts = sorted(face_ts)[len(face_ts) // 2] if face_ts else \
                scene_best_clip_frame.get(scene_id, scene["start_sec"])

            results.append(SearchResult(
                scene_id=scene_id,
                episode_id=episode_id,
                episode_path=episode_paths.get(episode_id, ""),
                start_sec=scene["start_sec"],
                end_sec=scene["end_sec"],
                score=score,
                best_frame_sec=best_ts,
            ))

        return results

    def _search_dialogue(self, query_vector: np.ndarray, top_k: int) -> list[SearchResult]:
        """Search transcripts only."""
        results = self.db.search_transcripts(query_vector, top_k=top_k * 3)
        episode_paths = self._get_episode_paths()
        scene_lookup = self._get_scene_lookup()

        seen_scenes: set[str] = set()
        search_results = []

        for r in results:
            sid = r["scene_id"]
            if sid in seen_scenes:
                continue
            seen_scenes.add(sid)

            scene = scene_lookup.get(sid)
            if not scene:
                continue

            episode_id = r["episode_id"]
            search_results.append(SearchResult(
                scene_id=sid,
                episode_id=episode_id,
                episode_path=episode_paths.get(episode_id, ""),
                start_sec=scene["start_sec"],
                end_sec=scene["end_sec"],
                score=1.0 / (1.0 + r.get("_distance", 0)),
                transcript_snippet=r.get("text", "")[:200],
            ))

        return search_results[:top_k]

    def search_clips(self, query: str, top_k: int | None = None,
                     characters: list[str] | None = None,
                     dialogue: bool = False,
                     padding_sec: float = 3.0) -> list[ClipResult]:
        """Frame-level search — returns individual moments, not grouped by scene.

        Each result is a specific timestamp. Results are deduplicated so that
        no two results are within `padding_sec` of each other in the same episode.
        """
        top_k = top_k or settings.default_top_k
        query_vector = self.embedder.embed_text(query)
        episode_paths = self._get_episode_paths()

        # Dialogue mode: return clip results centered on transcript matches
        if dialogue:
            transcript_results = self.db.search_transcripts(query_vector, top_k=top_k * 5)
            allowed = self._get_character_scenes(characters) if characters else None

            accepted: list[ClipResult] = []
            seen_times: dict[str, list[float]] = {}

            for tr in transcript_results:
                if allowed is not None and tr["scene_id"] not in allowed:
                    continue
                eid = tr["episode_id"]
                ts = (tr["start_sec"] + tr["end_sec"]) / 2

                too_close = False
                for prev_ts in seen_times.get(eid, []):
                    if abs(ts - prev_ts) < padding_sec:
                        too_close = True
                        break
                if too_close:
                    continue

                seen_times.setdefault(eid, []).append(ts)
                accepted.append(ClipResult(
                    frame_id=tr.get("transcript_id", ""),
                    episode_id=eid,
                    episode_path=episode_paths.get(eid, ""),
                    scene_id=tr["scene_id"],
                    timestamp_sec=ts,
                    score=1.0 / (1.0 + tr.get("_distance", 0)),
                ))
                if len(accepted) >= top_k:
                    break
            return accepted

        # Check if query is just a character name
        query_is_just_name = characters and \
            query.strip().lower() in [c.lower() for c in characters]

        # Character filter
        allowed_scenes: set[str] | None = None
        char_face_frames: list[dict] | None = None

        if characters:
            faces_df = self.db.faces.to_pandas()
            labeled = faces_df[faces_df["character_label"] != ""]
            if not labeled.empty:
                scene_sets = []
                all_char_rows = []
                for char in characters:
                    char_mask = labeled["character_label"].str.lower() == char.lower()
                    char_rows = labeled[char_mask]
                    scene_sets.append(set(char_rows["scene_id"]))
                    all_char_rows.append(char_rows)
                if scene_sets:
                    allowed_scenes = scene_sets[0]
                    for s in scene_sets[1:]:
                        allowed_scenes &= s

                # For name-only queries, return frames where the character was detected
                if query_is_just_name and all_char_rows:
                    char_face_frames = all_char_rows[0].to_dict("records")

        # Name-only query: return face detection frames directly
        if query_is_just_name and char_face_frames:
            accepted: list[ClipResult] = []
            seen_times: dict[str, list[float]] = {}

            # Sort by timestamp for stable dedup
            char_face_frames.sort(key=lambda x: (x["episode_id"], x["timestamp_sec"]))

            for face in char_face_frames:
                eid = face["episode_id"]
                ts = face["timestamp_sec"]

                too_close = False
                for prev_ts in seen_times.get(eid, []):
                    if abs(ts - prev_ts) < padding_sec:
                        too_close = True
                        break
                if too_close:
                    continue

                seen_times.setdefault(eid, []).append(ts)
                accepted.append(ClipResult(
                    frame_id=face["frame_id"],
                    episode_id=eid,
                    episode_path=episode_paths.get(eid, ""),
                    scene_id=face["scene_id"],
                    timestamp_sec=ts,
                    score=1.0,
                ))
                if len(accepted) >= top_k:
                    break
            return accepted

        # Descriptive query: CLIP-rank, filtered to allowed scenes
        frame_results = self.db.search_frames(query_vector, top_k=top_k * 30)

        accepted: list[ClipResult] = []
        seen_times: dict[str, list[float]] = {}

        for fr in frame_results:
            if allowed_scenes is not None and fr["scene_id"] not in allowed_scenes:
                continue

            eid = fr["episode_id"]
            ts = fr["timestamp_sec"]

            # Check proximity to already-accepted results in same episode
            too_close = False
            for prev_ts in seen_times.get(eid, []):
                if abs(ts - prev_ts) < padding_sec:
                    too_close = True
                    break
            if too_close:
                continue

            seen_times.setdefault(eid, []).append(ts)
            accepted.append(ClipResult(
                frame_id=fr["frame_id"],
                episode_id=eid,
                episode_path=episode_paths.get(eid, ""),
                scene_id=fr["scene_id"],
                timestamp_sec=ts,
                score=1.0 / (1.0 + fr.get("_distance", 0)),
            ))

            if len(accepted) >= top_k:
                break

        return accepted

    def _get_character_scenes(self, characters: list[str]) -> set[str]:
        """Return scene_ids containing ALL specified characters."""
        faces_df = self.db.faces.to_pandas()
        labeled = faces_df[faces_df["character_label"] != ""]
        if labeled.empty:
            return set()
        scene_sets = []
        for char in characters:
            char_scenes = set(labeled[labeled["character_label"].str.lower() == char.lower()]["scene_id"])
            scene_sets.append(char_scenes)
        if not scene_sets:
            return set()
        result = scene_sets[0]
        for s in scene_sets[1:]:
            result &= s
        return result

    def _get_episode_paths(self) -> dict[str, str]:
        try:
            df = self.db.episodes.to_pandas()
            paths = dict(zip(df["episode_id"], df["file_path"]))
            if settings.media_root:
                root = settings.media_root.rstrip("/\\")
                paths = {
                    eid: f"{root}/{p}" if not Path(p).is_absolute() else p
                    for eid, p in paths.items()
                }
            return paths
        except Exception:
            return {}

    def _get_scene_lookup(self) -> dict[str, dict]:
        try:
            df = self.db.scenes.to_pandas()
            return {row["scene_id"]: row.to_dict() for _, row in df.iterrows()}
        except Exception:
            return {}
