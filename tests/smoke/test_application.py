import time
from pathlib import Path

from chess_ai_studio.application import Bridge, Studio
from chess_ai_studio.config import TrainConfig
from chess_ai_studio.desktop import document
from chess_ai_studio.jobs import Jobs
from chess_ai_studio.persistence import Store


def test_bridge_validation_and_assets(store: Store) -> None:
    studio = Studio(store)
    bridge = Bridge(studio)
    try:
        assert bridge.request({"action": "init"})["ok"]
        for invalid in [
            {"action": "exec"},
            {"action": "train", "config": {"batch": -1}},
            {"action": "new", "key": "../abc"},
            {"action": "save", "engine": "new.exe"},
            {"action": "move", "move": "e2e4"},
        ]:
            assert not bridge.request(invalid)["ok"]
        html = document()
        assert "SCRIPT_HASH" not in html and "https://" not in html
        assert "pywebviewready" in html and "script-src 'sha256-" in html
    finally:
        studio.close()


def test_play_undo_replay_export(store: Store, trained: str) -> None:
    studio = Studio(store)
    bridge = Bridge(studio)
    try:

        def send(action: str, **kw) -> dict:
            response = bridge.request({"action": action, **kw})
            assert response["ok"], response
            return response["data"]

        initial = send("new", key=trained, simulations=2)["play"]
        assert "e2e4" in initial["legal"]
        send("move", move="e2e4")
        deadline = time.monotonic() + 10
        while (p := send("poll")["play"])["thinking"] and time.monotonic() < deadline:
            time.sleep(0.02)
        assert p["moves"].startswith("1. e4 ") and p["legal"]
        assert send("undo")["play"]["fen"] == initial["fen"]
        assert Path(send("export", table="fen")["path"]).read_text() == initial["fen"]
        key = send("games")["rows"][0]["id"]
        assert len(send("game", key=key)["positions"]) > 1
        assert store.checkpoint(trained)["step"] == 1
    finally:
        studio.close()


def test_worker_cancel_restart(store: Store) -> None:
    jobs = Jobs(store)

    def wait() -> None:
        deadline = time.monotonic() + 40
        while jobs.poll()["active"]:
            assert time.monotonic() < deadline
            time.sleep(0.05)

    try:
        jobs.start("train", {"config": TrainConfig(games=10).model_dump()})
        jobs.control("pause")
        assert jobs.poll()["status"] == "paused"
        jobs.control("resume")
        jobs.control("stop")
        wait()
        assert jobs.status == "stopped"
        jobs.start("train", {"config": TrainConfig().model_dump()})
        wait()
        assert jobs.poll()["status"] == "finished", jobs.latest
        assert store.checkpoint("latest")["games"] == 1
    finally:
        jobs.close()
