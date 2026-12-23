"""Regression tests for Cortex daily transcript Google Drive 404 folder fallback."""
from __future__ import annotations

import asyncio
import importlib
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch


class _FakeResponse:
    def __init__(self, status_code: int, payload: dict | None = None, text: str = ""):
        self.status_code = status_code
        self._payload = payload or {}
        self.text = text

    def json(self) -> dict:
        return self._payload


class _FakeAsyncClient:
    def __init__(self, handler):
        self._handler = handler

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False

    async def get(self, url, **kwargs):
        return self._handler("GET", url, kwargs)

    async def post(self, url, **kwargs):
        return self._handler("POST", url, kwargs)

    async def patch(self, url, **kwargs):
        return self._handler("PATCH", url, kwargs)


class TestDriveTranscript404Fallback(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self._orig_env = dict(os.environ)
        os.environ["DATA_DIR"] = self._tmp.name
        os.environ["GDRIVE_SCREEN_FOLDER_ID"] = "working_screen_folder"
        os.environ["GDRIVE_AUDIO_FOLDER_ID"] = "missing_audio_folder"
        root = str(Path(__file__).resolve().parent.parent)
        if root not in sys.path:
            sys.path.insert(0, root)
        if "app" in sys.modules:
            del sys.modules["app"]
        self.app = importlib.import_module("app")
        self.app.init_db()

    def tearDown(self):
        os.environ.clear()
        os.environ.update(self._orig_env)
        if "app" in sys.modules:
            del sys.modules["app"]
        self._tmp.cleanup()

    def test_falls_back_to_transcripts_subfolder_on_404_and_caches(self):
        calls = []

        def fake_http(method, url, kwargs):
            calls.append((method, url, kwargs.get("content", b"")))
            if method == "GET":
                return _FakeResponse(200, {"files": []})
            if method == "POST":
                body = kwargs.get("content", b"")
                if b"missing_audio_folder" in body:
                    return _FakeResponse(404, text='{"error":{"code":404,"message":"File not found: missing_audio_folder"}}')
                if b"fallback_transcripts_folder" in body:
                    return _FakeResponse(200, {"id": "new_md_file_id"})
            if method == "PATCH":
                return _FakeResponse(200, {"id": "new_md_file_id"})
            raise AssertionError(f"Unexpected HTTP call: {method} {url}")

        with (
            patch.object(self.app, "gdrive_audio_ready", return_value=True),
            patch.object(self.app, "gdrive_screen_connected", return_value=False),
            patch.object(
                self.app,
                "gdrive_get_audio_target",
                new=AsyncMock(return_value=("fake_token", "missing_audio_folder")),
            ),
            patch.object(
                self.app,
                "gdrive_get_or_create_folder",
                new=AsyncMock(return_value="fallback_transcripts_folder"),
            ) as mock_folder,
            patch.object(self.app.httpx, "AsyncClient", side_effect=lambda **kw: _FakeAsyncClient(fake_http)),
        ):
            fid1 = asyncio.run(self.app.gdrive_sync_daily_transcript("2026-12-23"))
            self.assertEqual(fid1, "new_md_file_id")
            mock_folder.assert_awaited_once_with(
                "Transcripts", "working_screen_folder", access_token="fake_token"
            )
            self.assertEqual(
                self.app.get_state("gdrive_audio_fallback:missing_audio_folder"),
                "fallback_transcripts_folder",
            )

            # Second sync should reuse cached fallback folder & file id directly via PATCH (no 404 retry).
            calls.clear()
            fid2 = asyncio.run(self.app.gdrive_sync_daily_transcript("2026-12-23"))
            self.assertEqual(fid2, "new_md_file_id")
            self.assertEqual([c[0] for c in calls], ["PATCH"])


if __name__ == "__main__":
    unittest.main()
