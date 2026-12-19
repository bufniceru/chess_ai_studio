"""Bundled static document. No network server or remote dependencies."""

import base64
import hashlib
from importlib.resources import files

import torch
import webview

from .application import Bridge, Studio
from .persistence import Store


def document() -> str:
    web = files("chess_ai_studio").joinpath("web")

    def asset(name: str) -> str:
        return web.joinpath(name).read_text(encoding="utf-8")

    script = asset("studio.js")
    digest = base64.b64encode(hashlib.sha256(script.encode()).digest()).decode()
    return (
        asset("index.html")
        .replace("SCRIPT_HASH", digest)
        .replace("/*style*/", asset("studio.css"))
        .replace("/*script*/", script)
    )


def launch(store: Store, *, training_page: bool = False) -> None:
    def select(kind: str) -> str | None:
        if window is None:
            raise RuntimeError("The desktop window has closed")
        mode = webview.FileDialog.OPEN if kind == "engine" else webview.FileDialog.FOLDER
        selection = window.create_file_dialog(mode, allow_multiple=False)
        return str(selection[0]) if selection else None

    studio = Studio(store, select, training_page=training_page)
    runtime = "CUDA" if torch.cuda.is_available() else "CPU"
    window = webview.create_window(
        f"Chess AI Studio · {runtime}",
        html=document(),
        js_api=Bridge(studio),
        width=1390,
        height=900,
        min_size=(920, 680),
        maximized=True,
        background_color="#111519",
        text_select=True,
    )
    try:
        webview.start(private_mode=True)
    finally:
        studio.close()
