"""Audio downloader supporting direct URLs and YouTube links via yt-dlp."""

from __future__ import annotations

import re
import urllib.request
from pathlib import Path
from typing import Callable


def is_web_url(text: str) -> bool:
    """Return True if text appears to be a web URL or YouTube link."""
    clean = text.strip()
    return bool(
        clean.startswith(("http://", "https://", "www."))
        or "youtube.com" in clean
        or "youtu.be" in clean
    )


def get_cache_dir() -> Path:
    """Return the cache directory located in the same folder as main.py."""
    root_dir = Path(__file__).resolve().parents[2]
    cache_path = root_dir / "cache"
    cache_path.mkdir(parents=True, exist_ok=True)
    return cache_path


def sanitize_filename(name: str) -> str:
    """Sanitize title for safe cross-platform filesystem storage."""
    s = re.sub(r'[\\/*?:"<>|]', "", name)
    return s.strip()[:80] or "web_audio"


def download_audio_url(
    url: str,
    output_dir: Path | None = None,
    on_progress: Callable[[float, str], None] | None = None,
) -> Path:
    """Download audio from a YouTube link or direct audio URL.

    Returns the Path to the downloaded audio file stored in cache folder.
    """
    dest_dir = Path(output_dir) if output_dir is not None else get_cache_dir()
    dest_dir.mkdir(parents=True, exist_ok=True)
    clean_url = url.strip()
    if clean_url.startswith("www."):
        clean_url = "https://" + clean_url

    # Check for direct audio file URL first
    lower = clean_url.lower().split("?")[0]
    if lower.endswith((".mp3", ".wav", ".flac", ".ogg", ".m4a", ".aac")):
        filename = sanitize_filename(Path(lower).name)
        target = dest_dir / filename
        if on_progress:
            on_progress(0.1, f"Downloading direct audio: {filename}...")
        urllib.request.urlretrieve(clean_url, target)
        if on_progress:
            on_progress(1.0, f"Downloaded {target.name}")
        return target

    # Use yt-dlp for YouTube and streaming media
    try:
        import yt_dlp
    except ImportError as err:
        raise RuntimeError("yt-dlp is required to download YouTube links.") from err

    if on_progress:
        on_progress(0.1, "Extracting audio from link via yt-dlp...")

    target_tmpl = str(dest_dir / "%(title).60s [%(id)s].%(ext)s")

    def _progress_hook(d: dict) -> None:
        if d.get("status") == "downloading" and on_progress:
            tot = d.get("total_bytes") or d.get("total_bytes_estimate") or 0
            down = d.get("downloaded_bytes", 0)
            frac = min(0.95, down / tot) if tot > 0 else 0.4
            speed = d.get("_speed_str", "")
            on_progress(frac, f"Downloading: {frac*100:.0f}% {speed}".strip())
        elif d.get("status") == "finished" and on_progress:
            on_progress(0.95, "Extracting & converting audio stream...")

    ydl_opts = {
        "format": "bestaudio/best",
        "outtmpl": target_tmpl,
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "progress_hooks": [_progress_hook],
        "postprocessors": [
            {
                "key": "FFmpegExtractAudio",
                "preferredcodec": "mp3",
                "preferredquality": "192",
            }
        ],
    }

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(clean_url, download=True)
        if info is None:
            raise RuntimeError("Failed to extract audio information from link.")
        # Determine actual file downloaded
        target_path = None
        if "requested_downloads" in info and info["requested_downloads"]:
            target_path = Path(info["requested_downloads"][0]["filepath"])
        elif "_filename" in info:
            # Check if postprocessor changed extension to mp3
            base = Path(info["_filename"]).with_suffix(".mp3")
            target_path = base if base.is_file() else Path(info["_filename"])

        if target_path and target_path.is_file():
            if on_progress:
                on_progress(1.0, f"Ready: {target_path.name}")
            return target_path

        # Fallback: find newest file in dest_dir
        files = list(dest_dir.glob("*.*"))
        if files:
            files.sort(key=lambda p: p.stat().st_mtime, reverse=True)
            return files[0]

        raise FileNotFoundError("Audio file download completed but file was not found.")


def start_url_download_task(
    url: str,
    on_progress: Callable[[float, str], None],
    on_success: Callable[[Path], None],
    on_error: Callable[[Exception], None],
    output_dir: Path | None = None,
) -> None:
    """Run audio download in a background daemon thread."""
    import threading

    def _worker() -> None:
        try:
            target_dir = Path(output_dir) if output_dir is not None else get_cache_dir()
            p = download_audio_url(url, output_dir=target_dir, on_progress=on_progress)
            on_success(p)
        except Exception as exc:
            on_error(exc)

    threading.Thread(target=_worker, daemon=True).start()

