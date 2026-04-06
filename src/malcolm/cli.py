from pathlib import Path

import structlog
import typer
from rich.console import Console
from rich.table import Table

structlog.configure(
    processors=[
        structlog.dev.ConsoleRenderer(),
    ],
)

app = typer.Typer(name="malcolm", help="Semantic search over TV show episodes")
console = Console()


@app.command()
def ingest(
    path: Path = typer.Argument(..., help="Path to episode file or directory of episodes"),
    show: str = typer.Option("", "--show", "-s",
                             help="Show name (auto-detected from directory if omitted)"),
    force: bool = typer.Option(False, "--force", "-f",
                               help="Re-ingest even if already in database"),
):
    """Ingest episode(s) — extract frames, detect scenes, compute embeddings, transcribe."""
    from malcolm.ingest.embeddings import CLIPEmbedder
    from malcolm.ingest.pipeline import ingest_directory, ingest_episode
    from malcolm.storage.db import MalcolmDB

    db = MalcolmDB()
    embedder = CLIPEmbedder()
    show_name = show or None

    if path.is_dir():
        episode_ids = ingest_directory(path, db, embedder, show=show_name, force=force)
        console.print(f"[green]Ingested {len(episode_ids)} episodes[/green]")
    elif path.is_file():
        episode_id = ingest_episode(path, db, embedder, show=show_name)
        console.print(f"[green]Ingested episode {episode_id}[/green]")
    else:
        console.print(f"[red]Path not found: {path}[/red]")
        raise typer.Exit(1)


@app.command()
def search(
    query: str = typer.Argument(..., help="Natural language search query"),
    top_k: int = typer.Option(10, "--top", "-k", help="Number of results to return"),
    dialogue: bool = typer.Option(False, "--dialogue", "-d",
                                  help="Search dialogue/transcripts only"),
):
    """Search for scenes matching a natural language query."""
    from malcolm.ingest.embeddings import CLIPEmbedder
    from malcolm.search.engine import SearchEngine
    from malcolm.storage.db import MalcolmDB

    db = MalcolmDB()
    embedder = CLIPEmbedder()
    engine = SearchEngine(db, embedder)

    results = engine.search(query, top_k=top_k, dialogue=dialogue)

    if not results:
        console.print("[yellow]No results found.[/yellow]")
        return

    table = Table(title=f"Results for: {query}")
    table.add_column("#", style="dim", width=3)
    table.add_column("Episode", style="cyan")
    table.add_column("Time", style="green")
    table.add_column("Score", style="yellow", width=6)
    table.add_column("Dialogue", style="white", max_width=60)

    for i, r in enumerate(results, 1):
        episode_name = Path(r.episode_path).stem if r.episode_path else r.episode_id
        table.add_row(
            str(i),
            episode_name,
            f"{r.timecode_start} - {r.timecode_end}",
            f"{r.score:.3f}",
            r.transcript_snippet or "-",
        )

    console.print(table)


@app.command()
def extract(
    scene_id: str = typer.Argument(..., help="Scene ID from search results"),
    output: Path = typer.Option(Path("./clip.mp4"), "--output", "-o", help="Output file path"),
):
    """Extract a scene as a standalone clip file."""
    from malcolm.ingest.extract import extract_clip
    from malcolm.storage.db import MalcolmDB

    db = MalcolmDB()

    # Look up scene
    scenes_df = db.scenes.to_pandas()
    scene_row = scenes_df[scenes_df["scene_id"] == scene_id]

    if scene_row.empty:
        console.print(f"[red]Scene not found: {scene_id}[/red]")
        raise typer.Exit(1)

    scene = scene_row.iloc[0]
    episode_id = scene["episode_id"]

    # Look up episode path
    episodes_df = db.episodes.to_pandas()
    ep_row = episodes_df[episodes_df["episode_id"] == episode_id]

    if ep_row.empty:
        console.print(f"[red]Episode not found: {episode_id}[/red]")
        raise typer.Exit(1)

    episode_path = Path(ep_row.iloc[0]["file_path"])
    extract_clip(episode_path, scene["start_sec"], scene["end_sec"], output)
    console.print(f"[green]Extracted clip to {output}[/green]")


@app.command()
def play(
    scene_id: str = typer.Argument(..., help="Scene ID from search results"),
):
    """Play an episode starting at the matched scene timestamp."""
    import subprocess

    from malcolm.storage.db import MalcolmDB

    db = MalcolmDB()

    scenes_df = db.scenes.to_pandas()
    scene_row = scenes_df[scenes_df["scene_id"] == scene_id]

    if scene_row.empty:
        console.print(f"[red]Scene not found: {scene_id}[/red]")
        raise typer.Exit(1)

    scene = scene_row.iloc[0]
    episode_id = scene["episode_id"]

    episodes_df = db.episodes.to_pandas()
    ep_row = episodes_df[episodes_df["episode_id"] == episode_id]

    if ep_row.empty:
        console.print(f"[red]Episode not found: {episode_id}[/red]")
        raise typer.Exit(1)

    episode_path = ep_row.iloc[0]["file_path"]
    start_sec = scene["start_sec"]

    # Try IINA first, then mpv, then default
    try:
        subprocess.run(["open", "-a", "IINA", episode_path, "--args",
                        f"--mpv-start={start_sec}"], check=True)
    except (subprocess.CalledProcessError, FileNotFoundError):
        try:
            subprocess.run(["mpv", f"--start={start_sec}", episode_path], check=True)
        except FileNotFoundError:
            subprocess.run(["open", episode_path])


@app.command()
def serve(
    port: int = typer.Option(8095, "--port", "-p", help="Port to serve on"),
    host: str = typer.Option("127.0.0.1", "--host", help="Host to bind to"),
    media_root: str = typer.Option("", "--media-root", "-m",
                                   help="Base path prepended to relative file paths (for serving from a different machine)"),
):
    """Launch the web UI."""
    import uvicorn

    from malcolm.config import settings
    if media_root:
        settings.media_root = media_root
        console.print(f"[dim]Media root: {media_root}[/dim]")

    console.print(f"[green]Starting malcolm at http://{host}:{port}[/green]")
    uvicorn.run("malcolm.web.app:app", host=host, port=port, reload=False)


if __name__ == "__main__":
    app()
