"""STS-01 (Separate The Stems - 01) Application Entry Point.

Powered by Flet & ONNX Runtime. Supports native desktop GUI mode (--native)
and web server mode (--server / default) with browser-native audio.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import flet as ft
from fastapi import Request

from sts01.ui.app import main_flet


def parse_args() -> argparse.Namespace:
    """Parse command line arguments for STS-01 entry point."""
    parser = argparse.ArgumentParser(
        prog="sts01",
        description="STS-01: Modular Audio Stem Separation Workstation (Flet + ONNX Runtime)",
    )
    parser.add_argument(
        "--native",
        action="store_true",
        help="Launch as a standalone native desktop GUI window (direct hardware DAC audio)",
    )
    parser.add_argument(
        "--server",
        action="store_true",
        help="Launch in server mode serving browser clients (web audio in browser, default)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8080,
        help="Port to bind when running in web server mode (default: 8080)",
    )
    parser.add_argument(
        "--host",
        type=str,
        default="127.0.0.1",
        help="Host interface to bind in web server mode (default: 127.0.0.1)",
    )
    return parser.parse_args()


def init_workspace() -> None:
    """Ensure runtime folders exist."""
    for folder_name in ["weights", "export", "exports", "uploads", "cache", "assets/previews"]:
        Path(folder_name).mkdir(parents=True, exist_ok=True)


def main() -> None:
    """Initialize application workspace and launch Flet runner."""
    args = parse_args()
    init_workspace()

    if args.native:
        print("[*] Launching STS-01 in Native Desktop Mode (Direct Hardware DAC Audio)...")
        ft.run(
            main=main_flet,
            assets_dir="assets",
            view=ft.AppView.FLET_APP,
        )
    else:
        print(f"[*] Launching STS-01 Server Mode at http://{args.host}:{args.port} (Browser-Native Audio)...")
        import asyncio, json, uvicorn
        from fastapi.responses import StreamingResponse
        from sts01.audio.playback import get_active_playback

        app = ft.run(
            export_asgi_app=True,
            main=main_flet,
            assets_dir="assets",
            upload_dir="uploads",
        )

        @app.get("/api/audio/events")
        async def audio_events(request: Request):
            async def _stream():
                last_v = -1
                try:
                    while True:
                        if await request.is_disconnected():
                            break
                        ctrl = get_active_playback()
                        if ctrl and ctrl.web_state["version"] != last_v:
                            last_v = ctrl.web_state["version"]
                            yield f"data: {json.dumps(ctrl.web_state)}\n\n"
                        await asyncio.sleep(0.04)
                except (asyncio.CancelledError, GeneratorExit, Exception):
                    pass
            return StreamingResponse(
                _stream(),
                media_type="text/event-stream",
                headers={
                    "Cache-Control": "no-cache",
                    "Connection": "keep-alive",
                    "X-Accel-Buffering": "no",
                },
            )

        @app.get("/api/audio/state")
        def audio_state():
            ctrl = get_active_playback()
            return ctrl.web_state if ctrl else {"action": "none"}

        @app.get("/api/download")
        def download_file(file: str):
            from fastapi.responses import FileResponse
            from fastapi import HTTPException
            p = Path(file).resolve()
            if not p.is_file() or p.suffix.lower() not in (".wav", ".mp3", ".flac", ".ogg", ".m4a", ".zip"):
                raise HTTPException(status_code=404, detail="File not found")
            return FileResponse(path=str(p), filename=p.name, media_type="application/octet-stream")

        from starlette.staticfiles import StaticFiles
        from starlette.routing import Mount
        dl_route = app.routes.pop()
        state_route = app.routes.pop()
        events_route = app.routes.pop()
        app.routes.insert(0, Mount("/previews", app=StaticFiles(directory="assets/previews"), name="previews"))
        app.routes.insert(0, dl_route)
        app.routes.insert(0, state_route)
        app.routes.insert(0, events_route)

        uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()

