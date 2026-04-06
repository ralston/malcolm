# malcolm

Semantic search over TV show episodes — find scenes by what they look like or what characters say.

Ingest full episodes, and malcolm will split them into scenes, compute visual embeddings (OpenCLIP), transcribe dialogue (Whisper), and index everything in a local vector database (LanceDB). Then search with natural language and get back the exact scene timestamps.

## CLI commands

```bash
# Ingest a single episode or a directory of episodes
malcolm ingest <path>

# Hybrid visual + dialogue search
malcolm search <query>

# Dialogue-only search
malcolm search --dialogue <query>

# Cut a scene out as a standalone clip
malcolm extract <scene_id>

# Open episode at the matched scene timestamp (IINA/mpv)
malcolm play <scene_id>
```

## Setup

Requires Python 3.12+ and ffmpeg.

```bash
brew install ffmpeg
uv sync
```

## Usage

```bash
# Ingest episodes
uv run malcolm ingest /path/to/episodes/

# Search
uv run malcolm search "argument in the kitchen"
uv run malcolm search --dialogue "you're not the boss of me"

# Extract a matching scene as a clip
uv run malcolm extract <scene_id> -o clip.mp4
```

## Configuration

All settings can be overridden via environment variables with the `MALCOLM_` prefix:

| Variable | Default | Description |
|---|---|---|
| `MALCOLM_DB_PATH` | `~/.malcolm/db` | LanceDB storage location |
| `MALCOLM_CLIP_MODEL` | `ViT-L-14` | OpenCLIP model name |
| `MALCOLM_WHISPER_MODEL` | `medium` | Whisper model size |
| `MALCOLM_SCENE_THRESHOLD` | `40.0` | Scene detection sensitivity (higher = fewer scenes) |
| `MALCOLM_FPS` | `1.0` | Frame sampling rate |
