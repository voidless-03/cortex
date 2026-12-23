"""Cortex: RTMP screen/cam recording -> Drive + live frames + 24/7 voice memory."""
from __future__ import annotations

import asyncio
import array
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
import hmac
import html
import io
import json
import logging
import math
import os
import re
import secrets
import sqlite3
import struct
import subprocess
import tempfile
import threading
import time
import urllib.parse
import wave
from pathlib import Path
from typing import Any

import httpx
import screen_memory
import smarthome
from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("cortex")

RTMP_STREAM_KEY = os.environ.get("RTMP_STREAM_KEY", "").strip()
CORTEX_TOKEN = (os.environ.get("CORTEX_TOKEN") or os.environ.get("PHONE_HUB_TOKEN") or "").strip()
PUBLIC_URL = os.environ.get("PUBLIC_URL", "http://localhost:8013").rstrip("/")
GDRIVE_FOLDER_ID = os.environ.get("GDRIVE_FOLDER_ID", "").strip()
GDRIVE_SCREEN_FOLDER_ID = os.environ.get("GDRIVE_SCREEN_FOLDER_ID", GDRIVE_FOLDER_ID).strip()
GDRIVE_AUDIO_FOLDER_ID = os.environ.get("GDRIVE_AUDIO_FOLDER_ID", "").strip()
DISPLAY_TZ = os.environ.get("DISPLAY_TZ", "America/Toronto").strip()
DATA_DIR = Path(os.environ.get("DATA_DIR", "/data"))
WHISPER_FAST_MODEL = os.environ.get("WHISPER_FAST_MODEL", "base").strip() or "base"
WHISPER_FAST_THREADS = max(1, int(os.environ.get("WHISPER_FAST_THREADS", "4")))
WHISPER_HQ_MODEL = os.environ.get("WHISPER_HQ_MODEL", "large-v3-turbo").strip() or "large-v3-turbo"
WHISPER_HQ_THREADS = max(1, int(os.environ.get("WHISPER_HQ_THREADS", "2")))
GOOGLE_CLIENT_ID = os.environ.get("GOOGLE_CLIENT_ID", "").strip()
GOOGLE_CLIENT_SECRET = os.environ.get("GOOGLE_CLIENT_SECRET", "").strip()

LIVE_DIR = DATA_DIR / "live"
RECORDINGS_DIR = DATA_DIR / "recordings"
MIC_CHUNKS_DIR = DATA_DIR / "mic_chunks"
MODELS_DIR = DATA_DIR / "models"
LATEST_FRAME = LIVE_DIR / "latest.jpg"
LATEST_CAM_FRAME = LIVE_DIR / "cam.jpg"
DB_PATH = DATA_DIR / "cortex.db"
GDRIVE_TOKEN_PATH = DATA_DIR / "gdrive_token.json"
GDRIVE_SCREEN_TOKEN_PATH = DATA_DIR / "gdrive_screen_token.json"
OAUTH_STATE_PATH = DATA_DIR / "oauth_state.txt"

LIVE_DIR.mkdir(parents=True, exist_ok=True)
RECORDINGS_DIR.mkdir(parents=True, exist_ok=True)
MIC_CHUNKS_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)


@asynccontextmanager
async def lifespan(app: FastAPI):
    hq_warmup = asyncio.create_task(asyncio.to_thread(get_hq_model))
    try:
        yield
    finally:
        hq_warmup.cancel()
        try:
            await hq_warmup
        except asyncio.CancelledError:
            pass


app = FastAPI(title="Cortex", docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan)


# ---------------------------------------------------------------------------
# Database (SQLite WAL + FTS5)
# ---------------------------------------------------------------------------
def db() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH, timeout=15)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA busy_timeout=5000")
    return conn


def init_db() -> None:
    with db() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS memories (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now')),
                source TEXT NOT NULL,
                session_id TEXT DEFAULT '',
                speaker TEXT DEFAULT '',
                title TEXT DEFAULT '',
                text TEXT NOT NULL,
                raw_json TEXT DEFAULT ''
            );

            CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(
                title, text, speaker, source,
                content='memories', content_rowid='id'
            );

            CREATE TRIGGER IF NOT EXISTS memories_ai AFTER INSERT ON memories BEGIN
                INSERT INTO memories_fts(rowid, title, text, speaker, source)
                VALUES (new.id, new.title, new.text, new.speaker, new.source);
            END;
            CREATE TRIGGER IF NOT EXISTS memories_ad AFTER DELETE ON memories BEGIN
                INSERT INTO memories_fts(memories_fts, rowid, title, text, speaker, source)
                VALUES ('delete', old.id, old.title, old.text, old.speaker, old.source);
            END;
            CREATE TRIGGER IF NOT EXISTS memories_au AFTER UPDATE ON memories BEGIN
                INSERT INTO memories_fts(memories_fts, rowid, title, text, speaker, source)
                VALUES ('delete', old.id, old.title, old.text, old.speaker, old.source);
                INSERT INTO memories_fts(rowid, title, text, speaker, source)
                VALUES (new.id, new.title, new.text, new.speaker, new.source);
            END;

            CREATE TABLE IF NOT EXISTS recordings (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now')),
                filename TEXT NOT NULL,
                local_path TEXT NOT NULL,
                size_bytes INTEGER DEFAULT 0,
                duration_sec REAL DEFAULT 0,
                status TEXT NOT NULL DEFAULT 'pending_upload',
                gdrive_file_id TEXT DEFAULT '',
                gdrive_url TEXT DEFAULT '',
                transcript_text TEXT DEFAULT '',
                error_msg TEXT DEFAULT ''
            );

            CREATE TABLE IF NOT EXISTS state (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );
            """
        )
        smarthome.init_smarthome_db(conn)


init_db()


def set_state(key: str, value: str) -> None:
    with db() as conn:
        conn.execute(
            "INSERT INTO state(key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            (key, value),
        )


def get_state(key: str, default: str = "") -> str:
    with db() as conn:
        row = conn.execute("SELECT value FROM state WHERE key=?", (key,)).fetchone()
        return row["value"] if row else default


def add_memory(
    source: str,
    text: str,
    session_id: str = "",
    speaker: str = "",
    title: str = "",
    raw_json: str = "",
) -> int:
    clean = text.strip()
    if not clean:
        return 0
    with db() as conn:
        cur = conn.execute(
            "INSERT INTO memories(source, session_id, speaker, title, text, raw_json) VALUES (?, ?, ?, ?, ?, ?)",
            (source, session_id, speaker, title, clean, raw_json),
        )
        return int(cur.lastrowid)


# ---------------------------------------------------------------------------
# Auth
# ---------------------------------------------------------------------------
def _extract_token(request: Request, token: str | None) -> str:
    if token:
        return token.strip()
    auth = request.headers.get("authorization", "")
    if auth.lower().startswith("bearer "):
        return auth[7:].strip()
    return (request.headers.get("x-cortex-token") or request.headers.get("x-phone-hub-token") or "").strip()


def require_token(request: Request, token: str | None = None) -> None:
    if not CORTEX_TOKEN:
        raise HTTPException(status_code=503, detail="CORTEX_TOKEN not configured")
    given = _extract_token(request, token)
    if not given or not hmac.compare_digest(given, CORTEX_TOKEN):
        raise HTTPException(status_code=401, detail="Unauthorized")


def _is_internal_ip(ip: str) -> bool:
    if not ip:
        return False
    ip = ip.strip()
    if ip in ("127.0.0.1", "::1", "localhost"):
        return True
    if ip.startswith("172.") or ip.startswith("10.") or ip.startswith("192.168."):
        return True
    if ip.startswith("::ffff:172.") or ip.startswith("::ffff:10.") or ip.startswith("::ffff:127."):
        return True
    return False


# ---------------------------------------------------------------------------
# Transcription (Local faster-whisper + Silero VAD) & Media Helpers
# ---------------------------------------------------------------------------
def ffprobe_info(path: Path) -> tuple[float, bool]:
    duration = 0.0
    has_audio = False
    try:
        res = subprocess.run(
            [
                "ffprobe",
                "-v", "error",
                "-print_format", "json",
                "-show_format",
                "-show_streams",
                str(path),
            ],
            capture_output=True,
            text=True,
            timeout=20,
        )
        if res.returncode == 0 and res.stdout.strip():
            data = json.loads(res.stdout)
            duration = float(data.get("format", {}).get("duration") or 0.0)
            has_audio = any(s.get("codec_type") == "audio" for s in data.get("streams", []))
    except Exception as e:
        log.warning("ffprobe failed for %s: %s", path, e)
    return duration, has_audio


def extract_mp3(src: Path, dst: Path) -> bool:
    try:
        res = subprocess.run(
            [
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-i", str(src),
                "-vn", "-ac", "1", "-ar", "16000", "-b:a", "32k",
                str(dst),
            ],
            capture_output=True,
            text=True,
            timeout=180,
        )
        return res.returncode == 0 and dst.exists() and dst.stat().st_size > 256
    except Exception as e:
        log.warning("ffmpeg audio extract failed for %s: %s", src, e)
        return False


_fast_model = None
_fast_lock = threading.RLock()
_hq_model = None
_hq_lock = threading.RLock()
_hq_queue: asyncio.Queue | None = None


def _load_whisper(model_name: str, threads: int, label: str):
    t0 = time.monotonic()
    from faster_whisper import WhisperModel
    log.info("Loading %s faster-whisper model=%s int8 threads=%d dir=%s", label, model_name, threads, MODELS_DIR)
    m = WhisperModel(
        model_name,
        device="cpu",
        compute_type="int8",
        cpu_threads=threads,
        num_workers=1,
        download_root=str(MODELS_DIR),
    )
    log.info("Loaded %s faster-whisper model=%s in %.1fs", label, model_name, time.monotonic() - t0)
    return m


def get_fast_model():
    global _fast_model
    if _fast_model is not None:
        return _fast_model
    with _fast_lock:
        if _fast_model is None:
            _fast_model = _load_whisper(WHISPER_FAST_MODEL, WHISPER_FAST_THREADS, "FAST")
    return _fast_model


def get_hq_model():
    global _hq_model
    if _hq_model is not None:
        return _hq_model
    with _hq_lock:
        if _hq_model is None:
            _hq_model = _load_whisper(WHISPER_HQ_MODEL, WHISPER_HQ_THREADS, "HQ")
    return _hq_model


get_whisper_model = get_fast_model


def decode_pcm_f32(path: Path) -> bytes:
    if not path.exists() or path.stat().st_size < 256:
        return b""
    try:
        dec = subprocess.run(
            [
                "ffmpeg", "-hide_banner", "-loglevel", "error",
                "-i", str(path),
                "-vn", "-ac", "1", "-ar", "16000", "-f", "f32le", "-",
            ],
            capture_output=True,
            timeout=30,
        )
        return dec.stdout if dec.returncode == 0 else b""
    except Exception as e:
        log.warning("decode_pcm_f32 failed for %s: %s", path.name, e)
        return b""


def encode_f32_to_mp3(pcm_f32: bytes, dst: Path) -> bool:
    if not pcm_f32:
        return False
    try:
        res = subprocess.run(
            [
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-f", "f32le", "-ar", "16000", "-ac", "1", "-i", "-",
                "-c:a", "libmp3lame", "-b:a", "32k", str(dst),
            ],
            input=pcm_f32,
            capture_output=True,
            timeout=30,
        )
        return res.returncode == 0 and dst.exists() and dst.stat().st_size > 256
    except Exception as e:
        log.warning("encode_f32_to_mp3 failed for %s: %s", dst.name, e)
        return False


def _transcribe_with_model_sync(
    audio,
    model_getter,
    lock,
    label: str,
    initial_prompt: str = "",
    vad_filter: bool = False,
) -> tuple[str, str, float]:
    try:
        with lock:
            model = model_getter()
            segments, info = model.transcribe(
                audio,
                beam_size=1,
                vad_filter=vad_filter,
                vad_parameters={"min_silence_duration_ms": 500} if vad_filter else None,
                condition_on_previous_text=False,
                without_timestamps=True,
                temperature=0.0,
                initial_prompt=(initial_prompt or None),
            )
            parts = []
            for seg in segments:
                txt = (seg.text or "").strip()
                if txt and getattr(seg, "no_speech_prob", 0.0) < 0.75:
                    parts.append(txt)
            lang = getattr(info, "language", "") or ""
            prob = float(getattr(info, "language_probability", 0.0) or 0.0)
            return " ".join(parts).strip(), lang, prob
    except Exception as e:
        log.warning("Local Whisper (%s) error: %s", label, e)
        return "", "", 0.0


def _transcribe_fast_sync(audio, initial_prompt: str = "") -> tuple[str, str, float]:
    return _transcribe_with_model_sync(audio, get_fast_model, _fast_lock, "FAST", initial_prompt=initial_prompt)


def _transcribe_hq_sync(audio, vad_filter: bool = False) -> tuple[str, str, float]:
    return _transcribe_with_model_sync(audio, get_hq_model, _hq_lock, "HQ", vad_filter=vad_filter)


def _transcribe_audio_sync(audio) -> str:
    txt, _lang, _prob = _transcribe_fast_sync(audio)
    return txt


def _vad_speech_ts_sync(audio):
    from faster_whisper.vad import VadOptions, get_speech_timestamps
    return get_speech_timestamps(
        audio, VadOptions(threshold=0.5, min_silence_duration_ms=300)
    )


def _transcribe_file_sync(path: Path) -> str:
    if not path.exists() or path.stat().st_size < 256:
        return ""
    try:
        import numpy as np
        t0 = time.monotonic()
        raw = decode_pcm_f32(path)
        if len(raw) < 400:
            return ""
        audio = np.frombuffer(raw, dtype=np.float32)
        if not _vad_speech_ts_sync(audio):
            log.info("Video transcription skipped (no speech): %s", path.name)
            return ""
        txt, lang, prob = _transcribe_hq_sync(audio, vad_filter=True)
        took = time.monotonic() - t0
        log.info("Video transcribed %s (%s %.0f%% took=%.1fs): %s", path.name, lang, prob * 100, took, txt[:180])
        return txt
    except Exception as e:
        log.warning("Local Whisper HQ error for %s: %s", path.name, e)
        return ""


async def local_transcribe_file(path: Path) -> str:
    return await asyncio.to_thread(_transcribe_file_sync, path)


async def local_transcribe_bytes(audio_bytes: bytes, filename: str = "audio.wav") -> str:
    if not audio_bytes:
        return ""
    suffix = Path(filename).suffix or ".wav"
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tf:
            tf.write(audio_bytes)
            tmp_path = Path(tf.name)
        return await local_transcribe_file(tmp_path)
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


def pcm16_is_silent(pcm: bytes, threshold: int = 250) -> bool:
    if len(pcm) < 4:
        return True
    samples = struct.iter_unpack("<h", pcm[: (len(pcm) // 2) * 2])
    total = 0
    count = 0
    for i, (s,) in enumerate(samples):
        if i % 8 == 0:
            total += abs(s)
            count += 1
    return (total / max(count, 1)) < threshold


def wrap_pcm16_wav(pcm: bytes, sample_rate: int = 16000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm)
    return buf.getvalue()


_HALLUCINATIONS = {
    "thank you",
    "thanks for watching",
    "thank you for watching",
    "you",
    "bye",
    "bye bye",
    "subtitles by the amara org community",
    "mbc news",
    "silence",
}


def audio_speech_stats(path: Path) -> tuple[float, float, float]:
    try:
        res = subprocess.run(
            [
                "ffmpeg", "-hide_banner", "-loglevel", "error",
                "-i", str(path),
                "-vn", "-ac", "1", "-ar", "16000", "-f", "s16le", "-",
            ],
            capture_output=True,
            timeout=30,
        )
    except Exception as e:
        log.warning("audio_speech_stats ffmpeg failed for %s: %s", path, e)
        return 0.0, 0.0, -96.0
    pcm = res.stdout
    if res.returncode != 0 or len(pcm) < 3200:
        return 0.0, 0.0, -96.0
    even_len = (len(pcm) // 2) * 2
    pcm = pcm[:even_len]
    duration_sec = even_len / 32000.0
    step = 8000  # 250ms @ 16kHz mono s16le
    active_windows = 0
    max_db = -96.0
    for offset in range(0, even_len, step):
        chunk = pcm[offset : offset + step]
        if len(chunk) < 2:
            continue
        samples = array.array("h")
        samples.frombytes(chunk)
        if not samples:
            continue
        mean_sq = sum(s * s for s in samples) / len(samples)
        rms = math.sqrt(mean_sq)
        db = 20.0 * math.log10(max(rms, 1.0) / 32768.0)
        if db > max_db:
            max_db = db
        if db >= -40.0:
            active_windows += 1
    return duration_sec, active_windows * 0.25, max_db


def is_whisper_hallucination(text: str, active_sec: float, max_db: float) -> bool:
    norm = re.sub(r"[^a-z0-9\s]", "", text.lower()).strip()
    if not norm:
        return True
    if norm.startswith("subtitles by"):
        return True
    if norm in _HALLUCINATIONS and (max_db < -26.0 or active_sec < 1.5):
        return True
    return False


async def process_mic_chunk(chunk: Path) -> None:
    try:
        if not chunk.exists() or chunk.stat().st_size < 512:
            return
        duration_sec, active_sec, max_db = await asyncio.to_thread(audio_speech_stats, chunk)
        if duration_sec < 1.0 or active_sec < 0.5 or max_db < -38.0:
            log.info(
                "mic_247 skipped silent chunk %s (dur=%.1fs active=%.1fs max=%.1fdB)",
                chunk.name, duration_sec, active_sec, max_db,
            )
            return
        t0 = time.monotonic()
        text = await local_transcribe_file(chunk)
        took = time.monotonic() - t0
        if text and not is_whisper_hallucination(text, active_sec, max_db):
            add_memory(
                source="mic_247",
                session_id=f"mic-{time.strftime('%Y-%m-%d', time.gmtime())}",
                text=text,
            )
            log.info(
                "mic_247 saved %s (dur=%.1fs active=%.1fs max=%.1fdB took=%.1fs): %s",
                chunk.name, duration_sec, active_sec, max_db, took, text[:160],
            )
            try:
                cmd_res = await smarthome.handle_voice_transcript(db, text)
                if cmd_res:
                    log.info("smarthome voice command result: %s", cmd_res)
            except Exception as e:
                log.warning("smarthome voice command error: %s", e)
            if gdrive_audio_ready():
                try:
                    day_str = local_day_str()
                    tok, audio_folder_id = await gdrive_get_audio_target()
                    day_folder_id = await gdrive_get_or_create_folder(day_str, audio_folder_id, access_token=tok)
                    fid, _url = await gdrive_upload_file(
                        chunk, mime_type="audio/mpeg", remote_name=chunk.name, folder_id=day_folder_id, access_token=tok
                    )
                    log.info("Uploaded speech clip %s -> %sAudio/%s/ (%s)", chunk.name, "Private " if gdrive_screen_connected() else "Cortex/", day_str, fid)
                    await gdrive_sync_daily_transcript(day_str)
                except Exception as e:
                    log.warning("Drive audio sync failed for %s: %s", chunk.name, e)
        else:
            log.info(
                "mic_247 dropped non-speech/empty chunk %s (dur=%.1fs active=%.1fs max=%.1fdB took=%.1fs): %r",
                chunk.name, duration_sec, active_sec, max_db, took, text[:120],
            )
    finally:
        chunk.unlink(missing_ok=True)


async def _bg_upload_mic_clip(tmp_mp3: Path, clip_name: str, day_str: str) -> None:
    try:
        tok, audio_folder_id = await gdrive_get_audio_target()
        day_folder_id = await gdrive_get_or_create_folder(day_str, audio_folder_id, access_token=tok)
        fid, _url = await gdrive_upload_file(
            tmp_mp3, mime_type="audio/mpeg", remote_name=clip_name, folder_id=day_folder_id, access_token=tok
        )
        log.info("Uploaded speech clip %s -> %sAudio/%s/ (%s)", clip_name, "Private " if gdrive_screen_connected() else "Cortex/", day_str, fid)
        await gdrive_sync_daily_transcript(day_str)
    except Exception as e:
        log.warning("Drive audio sync failed for %s: %s", clip_name, e)
    finally:
        tmp_mp3.unlink(missing_ok=True)


async def hq_refine_worker() -> None:
    import numpy as np
    while True:
        try:
            if _hq_queue is None:
                await asyncio.sleep(0.25)
                continue
            mem_id, pcm_f32, day_str, already_cmd, dur, max_db = await _hq_queue.get()
            audio = np.frombuffer(pcm_f32, dtype=np.float32)
            t0 = time.monotonic()
            hq_text, hq_lang, hq_prob = await asyncio.to_thread(_transcribe_hq_sync, audio)
            took = time.monotonic() - t0
            if hq_text and not is_whisper_hallucination(hq_text, dur, max_db):
                if mem_id:
                    with db() as conn:
                        conn.execute("UPDATE memories SET text=? WHERE id=?", (hq_text, mem_id))
                else:
                    mem_id = add_memory(source="mic_247", session_id=f"mic-{day_str}", text=hq_text)
                log.info(
                    "mic_247 HQ refined #%d (%s %.0f%% took=%.1fs): %s",
                    mem_id, hq_lang, hq_prob * 100, took, hq_text[:180],
                )
                if not already_cmd:
                    try:
                        cmd_res = await smarthome.handle_voice_transcript(db, hq_text)
                        if cmd_res:
                            log.info("smarthome voice command (HQ fallback) result: %s", cmd_res)
                    except Exception as e:
                        log.warning("smarthome HQ fallback error: %s", e)
                if gdrive_audio_ready():
                    try:
                        await gdrive_sync_daily_transcript(day_str)
                    except Exception as e:
                        log.warning("Drive HQ transcript resync failed: %s", e)
            else:
                log.info("mic_247 HQ dropped empty/hallucinated (dur=%.1fs took=%.1fs): %r", dur, took, hq_text[:120])
        except asyncio.CancelledError:
            break
        except Exception:
            log.exception("hq_refine_worker error")


async def flush_utterance(audio_chunks: list[bytes]) -> None:
    import numpy as np
    pcm_f32 = b"".join(audio_chunks)
    if len(pcm_f32) < 16000 * 4 * 0.4:
        return
    audio = np.frombuffer(pcm_f32, dtype=np.float32)
    dur = len(audio) / 16000.0
    peak = float(np.max(np.abs(audio))) if len(audio) else 0.0
    max_db = 20.0 * math.log10(max(peak, 1e-6))

    t0 = time.monotonic()
    fast_prompt = smarthome.get_whisper_prompt(db)
    fast_text, fast_lang, fast_prob = await asyncio.to_thread(_transcribe_fast_sync, audio, fast_prompt)
    took = time.monotonic() - t0
    valid_fast = bool(fast_text and not is_whisper_hallucination(fast_text, dur, max_db))
    if not valid_fast and dur < 1.2:
        log.info("mic_247 FAST dropped short empty (dur=%.1fs max=%.1fdB took=%.2fs): %r", dur, max_db, took, fast_text[:120])
        return

    day_str = local_day_str()
    mem_id = 0
    cmd_res = None
    if valid_fast:
        mem_id = add_memory(
            source="mic_247",
            session_id=f"mic-{day_str}",
            text=fast_text,
        )
        log.info(
            "mic_247 FAST saved #%d (%s %.0f%% dur=%.1fs max=%.1fdB took=%.2fs): %s",
            mem_id, fast_lang, fast_prob * 100, dur, max_db, took, fast_text[:180],
        )
        # Fire smart-home command immediately BEFORE any Drive I/O or HQ refinement
        try:
            cmd_res = await smarthome.handle_voice_transcript(db, fast_text)
            if cmd_res:
                log.info("smarthome voice command result: %s", cmd_res)
        except Exception as e:
            log.warning("smarthome voice command error: %s", e)

    # Enqueue for HQ large-v3-turbo refinement (accurate Bangla + 99 languages)
    # Skip only if FAST already executed a confident English smart-home command.
    clean_en_cmd = bool(cmd_res and cmd_res.get("ok") and fast_lang == "en" and fast_prob >= 0.90)
    already_cmd = bool(cmd_res and (cmd_res.get("ok") or cmd_res.get("results")))
    if _hq_queue is not None and not clean_en_cmd:
        try:
            _hq_queue.put_nowait((mem_id, pcm_f32, day_str, already_cmd, dur, max_db))
        except asyncio.QueueFull:
            log.warning("mic_247 HQ queue full, skipping refinement for #%d", mem_id)

    # Encode & upload speech clip + daily transcript asynchronously in background
    if valid_fast and gdrive_audio_ready():
        ts = time.strftime("%Y-%m-%d_%H-%M-%S", time.gmtime())
        clip_name = f"mic_{ts}.mp3"
        tmp_mp3 = MIC_CHUNKS_DIR / f"upload_{ts}_{secrets.token_hex(2)}.mp3"
        ok = await asyncio.to_thread(encode_f32_to_mp3, pcm_f32, tmp_mp3)
        if ok:
            asyncio.create_task(_bg_upload_mic_clip(tmp_mp3, clip_name, day_str))
        else:
            tmp_mp3.unlink(missing_ok=True)


async def mic_chunk_watcher() -> None:
    import numpy as np
    preroll_bytes = int(16000 * 4 * 0.6)   # 0.6s pre-roll so wake word first syllable isn't clipped
    max_utt_bytes = int(16000 * 4 * 25.0)  # 25s max utterance cap
    trailing_sil_samples = int(16000 * 0.45)

    preroll = b""
    utterance: list[bytes] = []
    utterance_bytes = 0
    last_chunk_ts = 0.0

    while True:
        try:
            files = sorted(MIC_CHUNKS_DIR.glob("mic_*.mp3"))
            ready: list[Path] = []
            if len(files) > 1:
                ready.extend(files[:-1])
            if files:
                last = files[-1]
                try:
                    age = time.time() - last.stat().st_mtime
                except FileNotFoundError:
                    age = 0.0
                if age >= 4.0 or (get_state("is_streaming_mic", "0") != "1" and age >= 1.5):
                    ready.append(last)

            for f in ready:
                last_chunk_ts = time.monotonic()
                try:
                    pcm_f32 = await asyncio.to_thread(decode_pcm_f32, f)
                finally:
                    f.unlink(missing_ok=True)
                if len(pcm_f32) < 400:
                    continue
                audio = np.frombuffer(pcm_f32, dtype=np.float32)
                speech_ts = await asyncio.to_thread(_vad_speech_ts_sync, audio)

                if speech_ts:
                    if not utterance and preroll:
                        utterance.append(preroll)
                        utterance_bytes += len(preroll)
                    utterance.append(pcm_f32)
                    utterance_bytes += len(pcm_f32)
                    preroll = b""
                    ended_early = speech_ts[-1]["end"] <= (len(audio) - trailing_sil_samples)
                    if ended_early or utterance_bytes >= max_utt_bytes:
                        chunks = utterance
                        utterance = []
                        utterance_bytes = 0
                        preroll = pcm_f32[-preroll_bytes:]
                        await flush_utterance(chunks)
                else:
                    if utterance:
                        chunks = utterance
                        utterance = []
                        utterance_bytes = 0
                        preroll = pcm_f32[-preroll_bytes:]
                        await flush_utterance(chunks)
                    else:
                        preroll = pcm_f32[-preroll_bytes:]

            if utterance and last_chunk_ts and (time.monotonic() - last_chunk_ts) >= 2.5:
                chunks = utterance
                utterance = []
                utterance_bytes = 0
                await flush_utterance(chunks)
        except asyncio.CancelledError:
            break
        except Exception:
            log.exception("mic_chunk_watcher error")
        await asyncio.sleep(0.25)


# ---------------------------------------------------------------------------
# Google Drive OAuth & Resumable Upload
# ---------------------------------------------------------------------------
def gdrive_connected() -> bool:
    if not GDRIVE_TOKEN_PATH.exists():
        return False
    try:
        data = json.loads(GDRIVE_TOKEN_PATH.read_text())
        return bool(data.get("refresh_token"))
    except Exception:
        return False


def gdrive_screen_connected() -> bool:
    if not GDRIVE_SCREEN_TOKEN_PATH.exists():
        return False
    try:
        data = json.loads(GDRIVE_SCREEN_TOKEN_PATH.read_text())
        return bool(data.get("refresh_token"))
    except Exception:
        return False


async def _gdrive_access_token_from(token_path: Path) -> str:
    data = json.loads(token_path.read_text())
    refresh = data.get("refresh_token", "")
    if not refresh or not GOOGLE_CLIENT_ID or not GOOGLE_CLIENT_SECRET:
        raise RuntimeError("Google Drive OAuth credentials missing")
    async with httpx.AsyncClient(timeout=30) as client:
        r = await client.post(
            "https://oauth2.googleapis.com/token",
            data={
                "client_id": GOOGLE_CLIENT_ID,
                "client_secret": GOOGLE_CLIENT_SECRET,
                "refresh_token": refresh,
                "grant_type": "refresh_token",
            },
        )
        r.raise_for_status()
        return r.json()["access_token"]


async def gdrive_access_token() -> str:
    return await _gdrive_access_token_from(GDRIVE_TOKEN_PATH)


async def gdrive_screen_access_token() -> str:
    return await _gdrive_access_token_from(GDRIVE_SCREEN_TOKEN_PATH)


def gdrive_audio_ready() -> bool:
    return gdrive_screen_connected() or (gdrive_connected() and bool(GDRIVE_AUDIO_FOLDER_ID))


async def gdrive_get_or_create_private_folders() -> tuple[str, str, str]:
    tok = await gdrive_screen_access_token()
    root_id = get_state("gdrive_private_root_folder_id", "").strip()
    if not root_id:
        root_id = await gdrive_get_or_create_folder("Cortex", "root", access_token=tok)
        set_state("gdrive_private_root_folder_id", root_id)
    videos_id = get_state("gdrive_private_videos_folder_id", "").strip()
    if not videos_id:
        videos_id = await gdrive_get_or_create_folder("Videos", root_id, access_token=tok)
        set_state("gdrive_private_videos_folder_id", videos_id)
    audio_id = get_state("gdrive_private_audio_folder_id", "").strip()
    if not audio_id:
        audio_id = await gdrive_get_or_create_folder("Audio", root_id, access_token=tok)
        set_state("gdrive_private_audio_folder_id", audio_id)
    return root_id, videos_id, audio_id


async def gdrive_get_audio_target() -> tuple[str, str]:
    if gdrive_screen_connected():
        tok = await gdrive_screen_access_token()
        _root_id, _videos_id, audio_id = await gdrive_get_or_create_private_folders()
        return tok, audio_id
    return await gdrive_access_token(), GDRIVE_AUDIO_FOLDER_ID


async def gdrive_upload_file(
    path: Path,
    mime_type: str = "video/mp4",
    remote_name: str | None = None,
    folder_id: str | None = None,
    access_token: str | None = None,
) -> tuple[str, str]:
    token = access_token or await gdrive_access_token()
    size = path.stat().st_size
    target_folder = folder_id or GDRIVE_SCREEN_FOLDER_ID or GDRIVE_FOLDER_ID
    metadata = {"name": remote_name or path.name, "parents": [target_folder]}
    async with httpx.AsyncClient(timeout=600) as client:
        init = await client.post(
            "https://www.googleapis.com/upload/drive/v3/files?uploadType=resumable&fields=id,name,webViewLink",
            headers={
                "Authorization": f"Bearer {token}",
                "Content-Type": "application/json; charset=UTF-8",
                "X-Upload-Content-Type": mime_type,
                "X-Upload-Content-Length": str(size),
            },
            json=metadata,
        )
        if init.status_code not in (200, 201):
            raise RuntimeError(f"Drive init failed HTTP {init.status_code}: {init.text[:300]}")
        upload_url = init.headers.get("location")
        if not upload_url:
            raise RuntimeError("Drive resumable session missing Location header")

        with path.open("rb") as f:
            up = await client.put(
                upload_url,
                headers={
                    "Content-Type": mime_type,
                    "Content-Length": str(size),
                },
                content=f.read(),
            )
        if up.status_code not in (200, 201):
            raise RuntimeError(f"Drive upload failed HTTP {up.status_code}: {up.text[:300]}")
        body = up.json()
        file_id = body.get("id", "")
        if not file_id:
            raise RuntimeError("Drive upload response missing file id")
        url = body.get("webViewLink") or f"https://drive.google.com/file/d/{file_id}/view"
        return file_id, url


def _local_tz():
    try:
        from zoneinfo import ZoneInfo
        return ZoneInfo(DISPLAY_TZ)
    except Exception:
        return timezone(timedelta(hours=-5), "EST")


def local_day_str(dt: datetime | None = None) -> str:
    tz = _local_tz()
    cur = dt.astimezone(tz) if dt is not None else datetime.now(tz)
    return cur.strftime("%Y-%m-%d")


def format_local_time(iso_str: str) -> str:
    try:
        dt = datetime.fromisoformat(iso_str.replace("Z", "+00:00")).astimezone(_local_tz())
        return dt.strftime("%I:%M %p").lstrip("0")
    except Exception:
        return iso_str


_SOURCE_LABELS = {
    "mic_247": "24/7 Mic",
    "screen_activity": "Screen Activity",
    "screen_recording": "Screen",
    "cam_recording": "Camera",
    "note": "Note",
    "omi_transcript": "Transcript",
    "omi_memory": "Memory",
    "omi_audio": "Audio",
}


async def gdrive_get_or_create_folder(name: str, parent_id: str, access_token: str | None = None) -> str:
    cache_key = f"gdrive_folder:{parent_id}:{name}"
    if parent_id != "root":
        cached = get_state(cache_key, "").strip()
        if cached:
            return cached
    token = access_token or await gdrive_access_token()
    safe_name = name.replace("'", "\\'")
    q = urllib.parse.quote(
        f"name='{safe_name}' and mimeType='application/vnd.google-apps.folder' and '{parent_id}' in parents and trashed=false"
    )
    async with httpx.AsyncClient(timeout=30) as client:
        r = await client.get(
            f"https://www.googleapis.com/drive/v3/files?q={q}&fields=files(id,name)&pageSize=5",
            headers={"Authorization": f"Bearer {token}"},
        )
        r.raise_for_status()
        files = r.json().get("files", [])
        if files:
            fid = files[0]["id"]
            if parent_id != "root":
                set_state(cache_key, fid)
            return fid
        meta: dict[str, Any] = {"name": name, "mimeType": "application/vnd.google-apps.folder"}
        if parent_id and parent_id != "root":
            meta["parents"] = [parent_id]
        cr = await client.post(
            "https://www.googleapis.com/drive/v3/files?fields=id,name",
            headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
            json=meta,
        )
        cr.raise_for_status()
        fid = cr.json()["id"]
        if parent_id != "root":
            set_state(cache_key, fid)
        return fid


async def gdrive_sync_daily_transcript(day_str: str) -> str:
    if not gdrive_audio_ready():
        return ""
    tz = _local_tz()
    y, m, d = (int(x) for x in day_str.split("-"))
    start_utc = datetime(y, m, d, 0, 0, 0, tzinfo=tz).astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    end_utc = datetime(y, m, d, 23, 59, 59, tzinfo=tz).astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    with db() as conn:
        rows = conn.execute(
            "SELECT created_at, source, speaker, title, text FROM memories WHERE created_at >= ? AND created_at <= ? ORDER BY id ASC",
            (start_utc, end_utc),
        ).fetchall()

    lines = [f"# Cortex Transcripts — {day_str}", ""]
    for row in rows:
        t_lbl = format_local_time(row["created_at"])
        s_lbl = _SOURCE_LABELS.get(row["source"], row["source"])
        extra = f" · {row['speaker']}" if row["speaker"] else ""
        title_part = f"**{row['title']}** — " if row["title"] else ""
        text_clean = (row["text"] or "").strip().replace("\n", "\n  ")
        lines.append(f"- **{t_lbl}** *({s_lbl}{extra})*: {title_part}{text_clean}")
    md_bytes = ("\n".join(lines) + "\n").encode("utf-8")

    filename = f"{day_str}.md"
    token, raw_audio_folder_id = await gdrive_get_audio_target()
    audio_folder_id = raw_audio_folder_id
    fallback_state_key = f"gdrive_audio_fallback:{raw_audio_folder_id}"
    if not gdrive_screen_connected():
        cached_fallback = get_state(fallback_state_key, "").strip()
        if cached_fallback:
            audio_folder_id = cached_fallback
    cache_key = f"gdrive_transcript:{audio_folder_id}:{day_str}"
    file_id = get_state(cache_key, "").strip()

    async def _find_in_folder(client: httpx.AsyncClient, folder_id: str) -> str:
        q = urllib.parse.quote(
            f"name='{filename}' and '{folder_id}' in parents and trashed=false"
        )
        sr = await client.get(
            f"https://www.googleapis.com/drive/v3/files?q={q}&fields=files(id,name)&pageSize=5",
            headers={"Authorization": f"Bearer {token}"},
        )
        if sr.status_code == 200:
            found = sr.json().get("files", [])
            if found:
                return found[0]["id"]
        return ""

    async def _patch_file(client: httpx.AsyncClient, fid: str) -> bool:
        ur = await client.patch(
            f"https://www.googleapis.com/upload/drive/v3/files/{fid}?uploadType=media",
            headers={"Authorization": f"Bearer {token}", "Content-Type": "text/markdown; charset=utf-8"},
            content=md_bytes,
        )
        if ur.status_code == 404:
            return False
        if ur.status_code not in (200, 201):
            raise RuntimeError(f"Drive transcript patch HTTP {ur.status_code}: {ur.text[:250]}")
        return True

    async def _create_in_folder(client: httpx.AsyncClient, folder_id: str) -> httpx.Response:
        boundary = "cortex_md_boundary"
        meta = json.dumps({"name": filename, "parents": [folder_id]}).encode("utf-8")
        body = (
            f"--{boundary}\r\nContent-Type: application/json; charset=UTF-8\r\n\r\n".encode("utf-8")
            + meta
            + f"\r\n--{boundary}\r\nContent-Type: text/markdown; charset=UTF-8\r\n\r\n".encode("utf-8")
            + md_bytes
            + f"\r\n--{boundary}--\r\n".encode("utf-8")
        )
        return await client.post(
            "https://www.googleapis.com/upload/drive/v3/files?uploadType=multipart&fields=id",
            headers={
                "Authorization": f"Bearer {token}",
                "Content-Type": f"multipart/related; boundary={boundary}",
            },
            content=body,
        )

    async with httpx.AsyncClient(timeout=60) as client:
        if not file_id:
            file_id = await _find_in_folder(client, audio_folder_id)
            if file_id:
                set_state(cache_key, file_id)

        if file_id:
            if not await _patch_file(client, file_id):
                set_state(cache_key, "")
                file_id = ""

        if not file_id:
            cr = await _create_in_folder(client, audio_folder_id)
            if cr.status_code == 404 and not gdrive_screen_connected():
                fallback_parent = GDRIVE_SCREEN_FOLDER_ID or GDRIVE_FOLDER_ID
                if fallback_parent and fallback_parent != audio_folder_id:
                    log.warning(
                        "Drive audio folder %s returned 404; falling back to Transcripts/ under %s",
                        audio_folder_id,
                        fallback_parent,
                    )
                    set_state(f"gdrive_folder:{fallback_parent}:Transcripts", "")
                    audio_folder_id = await gdrive_get_or_create_folder(
                        "Transcripts", fallback_parent, access_token=token
                    )
                    set_state(fallback_state_key, audio_folder_id)
                    cache_key = f"gdrive_transcript:{audio_folder_id}:{day_str}"
                    existing_id = await _find_in_folder(client, audio_folder_id)
                    if existing_id and await _patch_file(client, existing_id):
                        file_id = existing_id
                        set_state(cache_key, file_id)
                    else:
                        cr = await _create_in_folder(client, audio_folder_id)
            if not file_id:
                if cr.status_code not in (200, 201):
                    raise RuntimeError(f"Drive transcript create HTTP {cr.status_code}: {cr.text[:250]}")
                file_id = cr.json()["id"]
                set_state(cache_key, file_id)

    log.info("Synced daily transcript %s -> Drive %s (%d entries)", filename, file_id, len(rows))
    return file_id


async def process_recording(rec_path_str: str) -> None:
    rec_path = Path(rec_path_str)
    if not rec_path.exists():
        log.warning("recording-done path does not exist: %s", rec_path_str)
        return
    try:
        resolved = rec_path.resolve()
        if not str(resolved).startswith(str(RECORDINGS_DIR.resolve())):
            log.warning("ignoring recording outside RECORDINGS_DIR: %s", resolved)
            return
    except Exception:
        return

    norm = str(resolved).replace("\\", "/")
    kind = "cam" if "/cam/" in norm else "screen"
    display_name = resolved.name if resolved.name.startswith(("cam_", "screen_")) else f"{kind}_{resolved.name}"

    size_bytes = resolved.stat().st_size
    duration, has_audio = await asyncio.to_thread(ffprobe_info, resolved)
    with db() as conn:
        cur = conn.execute(
            """INSERT INTO recordings(filename, local_path, size_bytes, duration_sec, status)
               VALUES (?, ?, ?, ?, 'pending_upload')""",
            (display_name, str(resolved), size_bytes, duration),
        )
        rec_id = int(cur.lastrowid)

    # Transcribe mic audio if present (discard tiny noise fragments <4 words)
    transcript = ""
    if has_audio and duration >= 2.0:
        tmp_mp3 = resolved.with_suffix(".tmp.mp3")
        try:
            ok = await asyncio.to_thread(extract_mp3, resolved, tmp_mp3)
            if ok:
                raw_tx = await local_transcribe_file(tmp_mp3)
                words = re.findall(r"[A-Za-z0-9\u0980-\u09FF]+", raw_tx or "")
                if raw_tx and len(words) >= 4 and not is_whisper_hallucination(raw_tx, duration, -20.0):
                    transcript = raw_tx.strip()
                elif raw_tx:
                    log.info("Dropped short/noise audio transcript for %s: %r", display_name, raw_tx[:80])
        finally:
            tmp_mp3.unlink(missing_ok=True)

    # Extract contextual visual Screen Activity memory via Tesseract + OFA PII scrub + free summary
    screen_info: dict[str, Any] = {}
    if kind == "screen" and duration >= 3.0:
        try:
            screen_info = await asyncio.to_thread(
                screen_memory.analyze_screen_video_sync, resolved, duration, transcript
            )
            log.info(
                "Screen memory %s: frames=%d unique=%d ofa=%s llm=%s activities=%s",
                display_name,
                screen_info.get("frames_analyzed", 0),
                screen_info.get("unique_screens", 0),
                screen_info.get("ofa_used", False),
                screen_info.get("summarizer_used", False),
                screen_info.get("activities", []),
            )
        except Exception as e:
            log.warning("Screen memory analysis failed for %s: %s", display_name, e)

    memory_body = ""
    if screen_info.get("summary"):
        acts = ", ".join(screen_info.get("activities", [])[:4]) or "Screen"
        dur_lbl = f"{int(round(duration / 60))}m" if duration >= 90 else f"{int(round(duration))}s"
        title = f"{acts} ({dur_lbl})"
        memory_body = screen_info["summary"] + (f"\n\nSpoken audio: {transcript}" if transcript else "")
        add_memory(
            source="screen_activity",
            title=title,
            text=memory_body,
            session_id=resolved.stem,
        )
    elif transcript:
        memory_body = transcript
        add_memory(
            source="screen_recording" if kind == "screen" else "cam_recording",
            title=f"{'Camera' if kind == 'cam' else 'Screen'} Recording: {display_name}",
            text=transcript,
            session_id=resolved.stem,
        )

    with db() as conn:
        conn.execute("UPDATE recordings SET transcript_text=? WHERE id=?", (memory_body, rec_id))

    if gdrive_screen_connected() or gdrive_connected():
        await _upload_recording_row(rec_id, resolved, display_name)
        if memory_body and gdrive_audio_ready():
            try:
                await gdrive_sync_daily_transcript(local_day_str())
            except Exception as e:
                log.warning("Drive transcript sync failed after recording %s: %s", display_name, e)


async def _upload_recording_row(rec_id: int, path: Path, remote_name: str | None = None) -> bool:
    if not path.exists():
        with db() as conn:
            conn.execute("UPDATE recordings SET status='error', error_msg='local file missing' WHERE id=?", (rec_id,))
        return False
    try:
        if gdrive_screen_connected():
            tok = await gdrive_screen_access_token()
            _root_id, videos_id, _audio_id = await gdrive_get_or_create_private_folders()
            await gdrive_upload_file(
                path,
                mime_type="video/mp4",
                remote_name=remote_name,
                folder_id=videos_id,
                access_token=tok,
            )
            with db() as conn:
                conn.execute(
                    "UPDATE recordings SET status='uploaded_private', gdrive_file_id='', gdrive_url='', error_msg='' WHERE id=?",
                    (rec_id,),
                )
            path.unlink(missing_ok=True)
            log.info("Uploaded %s -> Private Screen Drive (deleted local copy)", path.name)
            return True
        file_id, url = await gdrive_upload_file(path, mime_type="video/mp4", remote_name=remote_name)
        with db() as conn:
            conn.execute(
                "UPDATE recordings SET status='uploaded', gdrive_file_id=?, gdrive_url=?, error_msg='' WHERE id=?",
                (file_id, url, rec_id),
            )
        path.unlink(missing_ok=True)
        log.info("Uploaded %s -> Drive %s (deleted local copy)", path.name, file_id)
        return True
    except Exception as e:
        log.warning("Drive upload failed for %s: %s", path.name, e)
        with db() as conn:
            conn.execute(
                "UPDATE recordings SET status='pending_upload', error_msg=? WHERE id=?",
                (str(e)[:400], rec_id),
            )
        return False


async def sync_pending_uploads() -> dict[str, Any]:
    if not (gdrive_screen_connected() or gdrive_connected()):
        return {"ok": False, "error": "Google Drive not connected"}
    with db() as conn:
        rows = conn.execute(
            "SELECT id, filename, local_path FROM recordings WHERE status IN ('pending_upload', 'error') ORDER BY id ASC"
        ).fetchall()
    uploaded = 0
    failed = 0
    for r in rows:
        ok = await _upload_recording_row(int(r["id"]), Path(r["local_path"]), remote_name=r["filename"])
        if ok:
            uploaded += 1
        else:
            failed += 1
    return {"ok": True, "uploaded": uploaded, "failed": failed}


# ---------------------------------------------------------------------------
# Internal MediaMTX Hooks (Docker network only — never exposed via Nginx)
# ---------------------------------------------------------------------------
@app.post("/internal/rtmp-auth")
async def internal_rtmp_auth(request: Request) -> JSONResponse:
    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"ok": False}, status_code=401)
    action = (body.get("action") or "").lower()
    path = (body.get("path") or "").strip("/")
    ip = str(body.get("ip") or "")

    if action == "publish":
        allowed = {f"live/{RTMP_STREAM_KEY}", f"cam/{RTMP_STREAM_KEY}"}
        if RTMP_STREAM_KEY and any(hmac.compare_digest(path, exp) for exp in allowed):
            return JSONResponse({"ok": True}, status_code=200)
        log.warning("RTMP publish denied for path=%r ip=%s", path, ip)
        return JSONResponse({"ok": False}, status_code=401)

    if action == "read":
        if _is_internal_ip(ip):
            return JSONResponse({"ok": True}, status_code=200)
        log.warning("RTMP read denied for ip=%s path=%r", ip, path)
        return JSONResponse({"ok": False}, status_code=401)

    return JSONResponse({"ok": False}, status_code=401)


@app.post("/internal/stream-started")
async def internal_stream_started(request: Request) -> dict[str, Any]:
    try:
        body = await request.json()
    except Exception:
        body = {}
    path = str(body.get("path") or "").strip("/")
    now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    if path.startswith("cam/"):
        set_state("is_streaming_cam", "1")
        set_state("last_cam_started", now)
    elif path.startswith("mic/"):
        set_state("is_streaming_mic", "1")
        set_state("last_mic_started", now)
    else:
        set_state("is_streaming_screen", "1")
        set_state("last_stream_started", now)
    set_state("is_streaming", "1")
    log.info("RTMP stream started path=%s", path)
    return {"ok": True, "path": path}


@app.post("/internal/stream-ended")
async def internal_stream_ended(request: Request) -> dict[str, Any]:
    try:
        body = await request.json()
    except Exception:
        body = {}
    path = str(body.get("path") or "").strip("/")
    now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    if path.startswith("cam/"):
        set_state("is_streaming_cam", "0")
        set_state("last_cam_ended", now)
    elif path.startswith("mic/"):
        set_state("is_streaming_mic", "0")
        set_state("last_mic_ended", now)
    else:
        set_state("is_streaming_screen", "0")
        set_state("last_stream_ended", now)
    still_on = (
        get_state("is_streaming_screen", "0") == "1"
        or get_state("is_streaming_cam", "0") == "1"
        or get_state("is_streaming_mic", "0") == "1"
    )
    set_state("is_streaming", "1" if still_on else "0")
    log.info("RTMP stream ended path=%s", path)
    return {"ok": True, "path": path}


@app.post("/internal/recording-done")
async def internal_recording_done(request: Request, bg: BackgroundTasks) -> dict[str, Any]:
    body = await request.json()
    path = str(body.get("path") or "").strip()
    if path:
        bg.add_task(process_recording, path)
        log.info("Queued recording processing for %s", path)
    return {"ok": True, "queued": bool(path)}


# ---------------------------------------------------------------------------
# Public Health Endpoint
# ---------------------------------------------------------------------------
@app.get("/health")
async def health() -> dict[str, Any]:
    screen_age = round(max(0.0, time.time() - LATEST_FRAME.stat().st_mtime), 1) if LATEST_FRAME.exists() else None
    cam_age = round(max(0.0, time.time() - LATEST_CAM_FRAME.stat().st_mtime), 1) if LATEST_CAM_FRAME.exists() else None
    s_on = get_state("is_streaming_screen", "0") == "1"
    c_on = get_state("is_streaming_cam", "0") == "1"
    with db() as conn:
        rec_count = conn.execute("SELECT COUNT(*) FROM recordings").fetchone()[0]
        pending = conn.execute("SELECT COUNT(*) FROM recordings WHERE status='pending_upload'").fetchone()[0]
        mem_count = conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0]
    return {
        "ok": True,
        "streaming": s_on or c_on,
        "streaming_screen": s_on,
        "streaming_cam": c_on,
        "streaming_mic": False,
        "live_frame_age_sec": screen_age,
        "screen_frame_age_sec": screen_age,
        "cam_frame_age_sec": cam_age,
        "recordings_count": rec_count,
        "pending_uploads": pending,
        "memories_count": mem_count,
        "gdrive_connected": gdrive_connected(),
        "gdrive_screen_private": gdrive_screen_connected(),
        "gdrive_screen_folder_id": "" if gdrive_screen_connected() else GDRIVE_SCREEN_FOLDER_ID,
        "gdrive_audio_folder_id": "" if gdrive_screen_connected() else GDRIVE_AUDIO_FOLDER_ID,
        "transcribe_engine": f"local:{WHISPER_HQ_MODEL}(video)",
        "whisper_loaded": _hq_model is not None,
        "whisper_hq_loaded": _hq_model is not None,
    }


# ---------------------------------------------------------------------------
# Omi & Voice Memory Webhooks
# ---------------------------------------------------------------------------
@app.post("/omi/transcript")
async def omi_transcript(
    request: Request,
    token: str | None = Query(default=None),
    session_id: str = Query(default=""),
    uid: str = Query(default=""),
) -> dict[str, Any]:
    require_token(request, token)
    payload = await request.json()
    segments: list[Any]
    if isinstance(payload, list):
        segments = payload
    elif isinstance(payload, dict):
        segments = payload.get("segments") or payload.get("transcript_segments") or []
    else:
        segments = []

    lines: list[str] = []
    speakers: set[str] = set()
    for seg in segments:
        if not isinstance(seg, dict):
            continue
        txt = (seg.get("text") or "").strip()
        if not txt:
            continue
        spk = "Me" if seg.get("is_user") else (seg.get("speaker") or "")
        if spk:
            speakers.add(spk)
            lines.append(f"{spk}: {txt}")
        else:
            lines.append(txt)

    if lines:
        add_memory(
            source="omi_transcript",
            session_id=session_id or uid,
            speaker=", ".join(sorted(speakers)),
            text="\n".join(lines),
            raw_json=json.dumps(payload)[:16000],
        )
    return {"ok": True, "saved": len(lines)}


@app.post("/omi/memory")
async def omi_memory(
    request: Request,
    token: str | None = Query(default=None),
    uid: str = Query(default=""),
) -> dict[str, Any]:
    require_token(request, token)
    payload = await request.json()
    structured = payload.get("structured") if isinstance(payload, dict) else {}
    if not isinstance(structured, dict):
        structured = {}
    title = (structured.get("title") or "Omi Memory").strip()
    overview = (structured.get("overview") or "").strip()
    actions = structured.get("action_items") or []
    action_lines = [
        f"- {a.get('description') if isinstance(a, dict) else str(a)}"
        for a in actions
        if a
    ]
    segs = payload.get("transcript_segments") if isinstance(payload, dict) else []
    seg_lines = [
        (f"{'Me' if s.get('is_user') else s.get('speaker', '')}: {s.get('text', '').strip()}").lstrip(": ")
        for s in (segs or [])
        if isinstance(s, dict) and (s.get("text") or "").strip()
    ]
    parts = []
    if overview:
        parts.append(overview)
    if action_lines:
        parts.append("Action items:\n" + "\n".join(action_lines))
    if seg_lines:
        parts.append("Transcript:\n" + "\n".join(seg_lines))
    full_text = "\n\n".join(parts).strip()
    mid = 0
    if full_text:
        mid = add_memory(
            source="omi_memory",
            session_id=str(payload.get("id") or uid) if isinstance(payload, dict) else uid,
            title=title,
            text=full_text,
            raw_json=json.dumps(payload)[:24000],
        )
    return {"ok": True, "memory_id": mid}


@app.post("/omi/audio")
async def omi_audio(
    request: Request,
    token: str | None = Query(default=None),
    sample_rate: int = Query(default=16000),
    uid: str = Query(default=""),
) -> dict[str, Any]:
    require_token(request, token)
    pcm = await request.body()
    sr = max(8000, min(48000, int(sample_rate)))
    duration_sec = len(pcm) / max(sr * 2, 1)
    if duration_sec < 1.0 or pcm16_is_silent(pcm):
        return {"ok": True, "skipped": True, "duration_sec": round(duration_sec, 2)}
    wav_bytes = wrap_pcm16_wav(pcm, sample_rate=sr)
    text = await local_transcribe_bytes(wav_bytes, filename="omi.wav")
    mid = 0
    if text:
        mid = add_memory(source="omi_audio", session_id=uid, text=text)
    return {"ok": True, "memory_id": mid, "text": text, "duration_sec": round(duration_sec, 2)}


@app.post("/memory/note")
async def memory_note(
    request: Request,
    token: str | None = Query(default=None),
) -> dict[str, Any]:
    require_token(request, token)
    ctype = request.headers.get("content-type", "").lower()
    if "multipart/form-data" in ctype:
        form = await request.form()
        title = str(form.get("title") or "").strip()
        text = str(form.get("text") or "").strip()
        audio = form.get("file") or form.get("audio")
        if audio and hasattr(audio, "read"):
            raw = await audio.read()
            fname = getattr(audio, "filename", None) or "note.m4a"
            tr = await local_transcribe_bytes(raw, filename=fname)
            if tr:
                text = f"{text}\n{tr}".strip() if text else tr
    elif "application/json" in ctype:
        body = await request.json()
        title = str(body.get("title") or "").strip()
        text = str(body.get("text") or "").strip()
    else:
        raw = await request.body()
        title = ""
        text = raw.decode("utf-8", "ignore").strip()

    if not text:
        return {"ok": False, "error": "empty note"}
    mid = add_memory(source="note", title=title, text=text)
    return {"ok": True, "memory_id": mid, "text": text}


@app.get("/memory/search")
async def memory_search(
    request: Request,
    q: str = Query(default=""),
    source: str = Query(default=""),
    from_ts: str = Query(default=""),
    to_ts: str = Query(default=""),
    limit: int = Query(default=50, ge=1, le=200),
    token: str | None = Query(default=None),
) -> dict[str, Any]:
    require_token(request, token)
    q = q.strip()
    source = source.strip()
    from_ts = from_ts.strip()
    to_ts = to_ts.strip()
    if len(from_ts) == 10:
        from_ts = f"{from_ts}T00:00:00Z"
    if len(to_ts) == 10:
        to_ts = f"{to_ts}T23:59:59Z"

    where: list[str] = []
    params: list[Any] = []
    if source:
        where.append("m.source = ?")
        params.append(source)
    if from_ts:
        where.append("m.created_at >= ?")
        params.append(from_ts)
    if to_ts:
        where.append("m.created_at <= ?")
        params.append(to_ts)

    with db() as conn:
        if not q:
            where_sql = (" WHERE " + " AND ".join(where)) if where else ""
            params.append(limit)
            rows = conn.execute(
                f"SELECT m.id, m.created_at, m.source, m.session_id, m.speaker, m.title, m.text FROM memories m{where_sql} ORDER BY m.id DESC LIMIT ?",
                params,
            ).fetchall()
        else:
            # Quote FTS tokens safely
            safe_q = " ".join('"' + tok.replace('"', "") + '"' for tok in q.split() if tok.strip())
            fts_where = ["memories_fts MATCH ?"] + where
            fts_params: list[Any] = [safe_q] + params + [limit]
            rows = conn.execute(
                f"""SELECT m.id, m.created_at, m.source, m.session_id, m.speaker, m.title, m.text
                    FROM memories_fts f JOIN memories m ON m.id = f.rowid
                    WHERE {' AND '.join(fts_where)}
                    ORDER BY m.id DESC LIMIT ?""",
                fts_params,
            ).fetchall()
    return {"ok": True, "count": len(rows), "items": [dict(r) for r in rows]}


@app.get("/memory/recent")
async def memory_recent(
    request: Request,
    limit: int = Query(default=30, ge=1, le=100),
    token: str | None = Query(default=None),
) -> dict[str, Any]:
    require_token(request, token)
    with db() as conn:
        rows = conn.execute(
            "SELECT id, created_at, source, session_id, speaker, title, text FROM memories ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
    return {"ok": True, "count": len(rows), "items": [dict(r) for r in rows]}


# ---------------------------------------------------------------------------
# Live Screen & Recordings Endpoints
# ---------------------------------------------------------------------------
@app.post("/screen/snap")
async def screen_snap(request: Request, token: str | None = Query(default=None)) -> dict[str, Any]:
    require_token(request, token)
    ctype = request.headers.get("content-type", "").lower()
    raw: bytes = b""
    if "multipart/form-data" in ctype:
        form = await request.form()
        f = form.get("file") or form.get("image")
        if f and hasattr(f, "read"):
            raw = await f.read()
    else:
        raw = await request.body()
    if len(raw) < 100:
        raise HTTPException(status_code=400, detail="Empty or invalid image")
    tmp = LIVE_DIR / "snap.tmp"
    tmp.write_bytes(raw)
    os.replace(tmp, LATEST_FRAME)
    return {"ok": True, "bytes": len(raw)}


@app.get("/screen/latest.jpg")
async def screen_latest(request: Request, token: str | None = Query(default=None)):
    require_token(request, token)
    if not LATEST_FRAME.exists():
        raise HTTPException(status_code=404, detail="No screen frame yet")
    return FileResponse(
        LATEST_FRAME,
        media_type="image/jpeg",
        headers={"Cache-Control": "no-store, max-age=0"},
    )


@app.get("/cam/latest.jpg")
async def cam_latest(request: Request, token: str | None = Query(default=None)):
    require_token(request, token)
    if not LATEST_CAM_FRAME.exists():
        raise HTTPException(status_code=404, detail="No camera frame yet")
    return FileResponse(
        LATEST_CAM_FRAME,
        media_type="image/jpeg",
        headers={"Cache-Control": "no-store, max-age=0"},
    )


@app.get("/recordings")
async def recordings_list(
    request: Request,
    q: str = Query(default=""),
    from_ts: str = Query(default=""),
    to_ts: str = Query(default=""),
    limit: int = Query(default=100, ge=1, le=200),
    token: str | None = Query(default=None),
) -> dict[str, Any]:
    require_token(request, token)
    clauses: list[str] = []
    params: list[Any] = []
    q_clean = q.strip()
    if q_clean:
        like = f"%{q_clean}%"
        clauses.append("(filename LIKE ? OR transcript_text LIKE ?)")
        params.extend([like, like])
    if from_ts.strip():
        clauses.append("created_at >= ?")
        params.append(from_ts.strip())
    if to_ts.strip():
        clauses.append("created_at <= ?")
        params.append(to_ts.strip())
    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    with db() as conn:
        rows = conn.execute(
            f"""SELECT id, created_at, filename, size_bytes, duration_sec, status,
                       gdrive_file_id, gdrive_url, transcript_text, error_msg
                FROM recordings {where} ORDER BY id DESC LIMIT ?""",
            (*params, limit),
        ).fetchall()
    return {"ok": True, "count": len(rows), "items": [dict(r) for r in rows]}


@app.post("/recordings/sync-drive")
async def recordings_sync_drive(request: Request, token: str | None = Query(default=None)) -> dict[str, Any]:
    require_token(request, token)
    return await sync_pending_uploads()


# ---------------------------------------------------------------------------
# Google Drive OAuth (Optional 1-Click Connect)
# ---------------------------------------------------------------------------
@app.get("/auth/google")
async def auth_google(request: Request, token: str | None = Query(default=None)):
    require_token(request, token)
    if not GOOGLE_CLIENT_ID or not GOOGLE_CLIENT_SECRET:
        raise HTTPException(status_code=503, detail="Google OAuth client credentials missing")
    state = secrets.token_urlsafe(16)
    OAUTH_STATE_PATH.write_text(state)
    params = urllib.parse.urlencode(
        {
            "client_id": GOOGLE_CLIENT_ID,
            "redirect_uri": f"{PUBLIC_URL}/auth/google/callback",
            "response_type": "code",
            "scope": "https://www.googleapis.com/auth/drive",
            "access_type": "offline",
            "prompt": "consent",
            "state": state,
        }
    )
    return RedirectResponse(f"https://accounts.google.com/o/oauth2/v2/auth?{params}")


@app.get("/auth/google/screen")
async def auth_google_screen(request: Request, token: str | None = Query(default=None)):
    require_token(request, token)
    if not GOOGLE_CLIENT_ID or not GOOGLE_CLIENT_SECRET:
        raise HTTPException(status_code=503, detail="Google OAuth client credentials missing")
    state = f"screen:{secrets.token_urlsafe(16)}"
    OAUTH_STATE_PATH.write_text(state)
    params = urllib.parse.urlencode(
        {
            "client_id": GOOGLE_CLIENT_ID,
            "redirect_uri": f"{PUBLIC_URL}/auth/google/callback",
            "response_type": "code",
            "scope": "https://www.googleapis.com/auth/drive.file",
            "access_type": "offline",
            "prompt": "consent",
            "state": state,
        }
    )
    return RedirectResponse(f"https://accounts.google.com/o/oauth2/v2/auth?{params}")


@app.get("/auth/google/callback", response_class=HTMLResponse)
async def auth_google_callback(bg: BackgroundTasks, code: str = "", state: str = "", error: str = ""):
    if error:
        return HTMLResponse(f"<h2>Google OAuth error: {html.escape(error)}</h2>", status_code=400)
    saved_state = OAUTH_STATE_PATH.read_text().strip() if OAUTH_STATE_PATH.exists() else ""
    if not state or not saved_state or not hmac.compare_digest(state, saved_state):
        return HTMLResponse("<h2>Invalid OAuth state. Try connecting again from the dashboard.</h2>", status_code=400)
    OAUTH_STATE_PATH.unlink(missing_ok=True)
    async with httpx.AsyncClient(timeout=30) as client:
        r = await client.post(
            "https://oauth2.googleapis.com/token",
            data={
                "code": code,
                "client_id": GOOGLE_CLIENT_ID,
                "client_secret": GOOGLE_CLIENT_SECRET,
                "redirect_uri": f"{PUBLIC_URL}/auth/google/callback",
                "grant_type": "authorization_code",
            },
        )
    if r.status_code != 200:
        return HTMLResponse(f"<h2>Token exchange failed: {html.escape(r.text[:400])}</h2>", status_code=400)
    tok_data = r.json()
    if saved_state.startswith("screen:"):
        GDRIVE_SCREEN_TOKEN_PATH.write_text(json.dumps(tok_data))
        os.chmod(GDRIVE_SCREEN_TOKEN_PATH, 0o600)
        with db() as conn:
            conn.execute(
                "DELETE FROM kv_state WHERE key IN ('gdrive_screen_owner_folder_id','gdrive_private_root_folder_id','gdrive_private_videos_folder_id','gdrive_private_audio_folder_id') OR key LIKE 'gdrive_folder:%'"
            )
        root_id, _videos_id, _audio_id = await gdrive_get_or_create_private_folders()
        folder_url = f"https://drive.google.com/drive/folders/{html.escape(root_id)}"
        bg.add_task(sync_pending_uploads)
        return HTMLResponse(
            f"""<!doctype html><html><head><meta name="viewport" content="width=device-width,initial-scale=1"></head>
            <body style="background:#0c0e13;color:#e8ecf5;font-family:system-ui,-apple-system,sans-serif;padding:32px 20px;line-height:1.5;max-width:480px;margin:0 auto;">
            <h2 style="margin-top:0;">Connected!</h2>
            <p>Recorded videos and audio will now save privately to your <strong>Cortex</strong> folder (<strong>Videos</strong> &amp; <strong>Audio</strong>) in Google Drive. Only you can view or delete them.</p>
            <p style="margin-top:24px;"><a style="display:inline-block;background:#5b8cff;color:#fff;text-decoration:none;font-weight:600;padding:12px 18px;border-radius:10px;" href="{folder_url}" target="_blank" rel="noopener">Open Cortex Folder in Google Drive</a></p>
            </body></html>"""
        )
    GDRIVE_TOKEN_PATH.write_text(json.dumps(tok_data))
    os.chmod(GDRIVE_TOKEN_PATH, 0o600)
    bg.add_task(sync_pending_uploads)
    return HTMLResponse(
        f"""<!doctype html><html><body style="background:#0c0e13;color:#e8ecf5;font-family:system-ui;padding:40px;">
        <h2>Google Drive connected!</h2>
        <p>Pending recordings are uploading to folder <code>{html.escape(GDRIVE_FOLDER_ID)}</code> now.</p>
        <p><a style="color:#5b8cff" href="/?token={urllib.parse.quote(CORTEX_TOKEN)}">Back to Cortex Dashboard</a></p>
        </body></html>"""
    )


# ---------------------------------------------------------------------------
# Smart Home & Wake-Word API
# ---------------------------------------------------------------------------
@app.get("/smarthome/state")
async def smarthome_state(request: Request, token: str | None = Query(default=None)) -> dict[str, Any]:
    require_token(request, token)
    return {"ok": True, **smarthome.get_public_state(db)}


@app.post("/smarthome/config")
async def smarthome_config(request: Request, token: str | None = Query(default=None)) -> dict[str, Any]:
    require_token(request, token)
    body = await request.json()
    if not isinstance(body, dict):
        raise HTTPException(status_code=400, detail="Invalid JSON")
    smarthome.update_config(db, body)
    return {"ok": True, **smarthome.get_public_state(db)}


@app.post("/smarthome/discover/{provider}")
async def smarthome_discover(provider: str, request: Request, token: str | None = Query(default=None)) -> dict[str, Any]:
    require_token(request, token)
    try:
        res = await smarthome.discover_and_save(db, provider)
        return res
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e)[:280])


@app.post("/smarthome/devices")
async def smarthome_add_device(request: Request, token: str | None = Query(default=None)) -> dict[str, Any]:
    require_token(request, token)
    body = await request.json()
    name = str(body.get("name") or "").strip()
    provider = str(body.get("provider") or "webhook").strip().lower()
    device_type = str(body.get("device_type") or "switch").strip().lower()
    aliases = str(body.get("aliases") or "").strip()
    ext_id = str(body.get("external_id") or "").strip() or f"custom-{secrets.token_hex(6)}"
    meta = body.get("meta") if isinstance(body.get("meta"), dict) else {}
    if not meta:
        for k in ("on_url", "off_url", "press_url", "url", "method"):
            if body.get(k):
                meta[k] = str(body[k]).strip()
    if not name:
        raise HTTPException(status_code=400, detail="Device name is required")
    with db() as conn:
        cur = conn.execute(
            """INSERT INTO smarthome_devices(name, aliases, provider, external_id, device_type, meta_json)
               VALUES (?, ?, ?, ?, ?, ?)
               ON CONFLICT(provider, external_id) DO UPDATE SET
                 name=excluded.name, aliases=excluded.aliases, device_type=excluded.device_type, meta_json=excluded.meta_json""",
            (name, aliases, provider, ext_id, device_type, json.dumps(meta)),
        )
        dev_id = int(cur.lastrowid)
    return {"ok": True, "device_id": dev_id}


@app.delete("/smarthome/devices/{device_id}")
async def smarthome_delete_device(device_id: int, request: Request, token: str | None = Query(default=None)) -> dict[str, Any]:
    require_token(request, token)
    with db() as conn:
        conn.execute("DELETE FROM smarthome_devices WHERE id=?", (device_id,))
    return {"ok": True}


@app.post("/smarthome/devices/{device_id}/action")
async def smarthome_device_action(device_id: int, request: Request, token: str | None = Query(default=None)) -> dict[str, Any]:
    require_token(request, token)
    body = await request.json()
    action = str(body.get("action") or "on").strip().lower()
    val = body.get("value")
    value = int(val) if val is not None and str(val).strip() != "" else None
    with db() as conn:
        row = conn.execute("SELECT * FROM smarthome_devices WHERE id=?", (device_id,)).fetchone()
    if not row:
        raise HTTPException(status_code=404, detail="Device not found")
    res = await smarthome.execute_device_action(db, dict(row), action, value, transcript="(manual tap)", command=action)
    return {"ok": res["ok"], "result": res}


@app.post("/smarthome/command")
async def smarthome_command(request: Request, token: str | None = Query(default=None)) -> dict[str, Any]:
    require_token(request, token)
    body = await request.json()
    text = str(body.get("text") or "").strip()
    if not text:
        raise HTTPException(status_code=400, detail="text is required")
    res = await smarthome.handle_voice_transcript(db, text)
    if res is None:
        return {"ok": False, "matched": False, "error": "Wake word not found in text"}
    return res


# ---------------------------------------------------------------------------
# Dashboard UI
# ---------------------------------------------------------------------------
@app.get("/", response_class=HTMLResponse)
async def dashboard(request: Request, token: str | None = Query(default=None)):
    require_token(request, token)
    tok_q = urllib.parse.quote(CORTEX_TOKEN)
    connected = gdrive_connected()
    screen_private = gdrive_screen_connected()
    with db() as conn:
        recs = conn.execute(
            "SELECT created_at, filename, size_bytes, duration_sec, status, gdrive_url, transcript_text FROM recordings ORDER BY id DESC LIMIT 30"
        ).fetchall()
        mems = conn.execute(
            "SELECT created_at, source, speaker, title, text FROM memories ORDER BY id DESC LIMIT 30"
        ).fetchall()

    rec_count = len(recs)
    rec_rows = "".join(
        f"""<div class="rec-card">
          <div class="meta">
            <span class="ts" data-iso="{html.escape(r['created_at'])}">{html.escape(r['created_at'])}</span>
            <span class="badge">{r['duration_sec']:.0f}s</span>
            <span class="badge">{r['size_bytes']/1024/1024:.1f} MB</span>
            <span class="badge {'mic_247' if r['status'] in ('uploaded', 'uploaded_private') else ''}">{'saved privately' if r['status'] == 'uploaded_private' else html.escape(r['status'])}</span>
          </div>
          <div class="rec-name">{html.escape(r['filename'])}</div>
          {f'<div class="sub">{html.escape(r["transcript_text"][:280])}</div>' if r['transcript_text'] else ''}
          {f'<a class="btn-link" href="{html.escape(r["gdrive_url"])}" target="_blank" rel="noopener">Open in Google Drive</a>' if (r['gdrive_url'] and r['status'] != 'uploaded_private') else ''}
        </div>"""
        for r in recs
    ) or '<div class="empty">No screen or camera recordings yet.</div>'

    mem_rows = "".join(
        f"""<div class="item">
          <div class="meta"><span class="ts" data-iso="{html.escape(m['created_at'])}">{html.escape(m['created_at'])}</span><span class="badge {html.escape(m['source'])}">{html.escape(m['source'])}</span>{'<span>' + html.escape(m['speaker']) + '</span>' if m['speaker'] else ''}</div>
          {f'<div class="item-title">{html.escape(m["title"])}</div>' if m['title'] else ''}
          <div class="txt">{html.escape(m['text'][:600])}</div>
        </div>"""
        for m in mems
    ) or '<div class="empty">No voice memories yet.</div>'

    drive_shortcuts = ""
    if screen_private:
        drive_shortcuts = '<div class="drive-grid"><span class="stat-pill on">Drive → Private (owner only)</span></div>'
    elif GDRIVE_SCREEN_FOLDER_ID:
        drive_shortcuts = (
            '<div class="drive-grid">'
            f'<a class="btn secondary drive-btn" href="https://drive.google.com/drive/folders/{html.escape(GDRIVE_SCREEN_FOLDER_ID)}" target="_blank" rel="noopener">Open Screen Folder</a>'
            '</div>'
        )

    drive_pill = (
        '<span class="stat-pill on">Drive</span>'
        if connected
        else f'<a class="btn connect-btn" href="/auth/google?token={tok_q}">Connect Drive</a>'
    )
    s_on = get_state("is_streaming_screen", "0") == "1"
    c_on = get_state("is_streaming_cam", "0") == "1"
    m_on = get_state("is_streaming_mic", "0") == "1"
    live_dot_cls = "dot show" if (s_on or c_on) else "dot"

    return HTMLResponse(
        f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover" />
  <meta name="apple-mobile-web-app-capable" content="yes" />
  <meta name="apple-mobile-web-app-status-bar-style" content="black-translucent" />
  <meta name="theme-color" content="#0c0e13" />
  <meta name="robots" content="noindex, nofollow" />
  <title>Cortex</title>
  <style>
    * {{ box-sizing:border-box; }}
    html, body {{ background:#0c0e13; color:#e8ecf5; font-family:ui-sans-serif,system-ui,-apple-system,BlinkMacSystemFont,sans-serif; margin:0; padding:0; overflow-x:hidden; -webkit-tap-highlight-color:transparent; }}
    a {{ color:#7aa2ff; text-decoration:none; }}
    .topbar {{ position:fixed; top:0; left:0; right:0; z-index:30; background:rgba(12,14,19,0.94); backdrop-filter:blur(16px); -webkit-backdrop-filter:blur(16px); border-bottom:1px solid #1f2636; padding:calc(10px + env(safe-area-inset-top)) 14px 10px; }}
    .topbar-inner {{ max-width:920px; margin:0 auto; display:flex; flex-direction:column; gap:8px; }}
    .brand-row {{ display:flex; align-items:center; justify-content:space-between; gap:8px; flex-wrap:wrap; }}
    .brand {{ font-size:20px; font-weight:750; letter-spacing:-0.02em; margin:0; display:flex; align-items:center; gap:8px; }}
    .stats {{ display:flex; align-items:center; gap:6px; flex-wrap:wrap; }}
    .stat-pill {{ font-size:11px; font-weight:700; padding:4px 9px; border-radius:999px; background:#191f2d; color:#7f8aa4; border:1px solid #262e42; white-space:nowrap; }}
    .stat-pill.on {{ background:#132f28; color:#4ee3ae; border-color:#1f5747; }}
    .stat-pill.live {{ background:#3b161b; color:#ff7b82; border-color:#6d232b; }}
    .connect-btn {{ padding:5px 10px; font-size:12px; min-height:32px; }}
    .bottom-nav {{ position:fixed; left:0; right:0; bottom:0; z-index:30; background:rgba(12,14,19,0.94); backdrop-filter:blur(16px); -webkit-backdrop-filter:blur(16px); border-top:1px solid #1f2636; padding:8px 12px calc(10px + env(safe-area-inset-bottom)); }}
    .bottom-nav-inner {{ max-width:920px; margin:0 auto; }}
    .tabs {{ display:grid; grid-template-columns:repeat(4,1fr); gap:6px; background:#121621; border:1px solid #22293b; border-radius:12px; padding:4px; }}
    .tab-btn {{ appearance:none; border:0; background:transparent; color:#93a0bd; font-size:14px; font-weight:650; padding:9px 8px; min-height:40px; border-radius:9px; cursor:pointer; display:flex; align-items:center; justify-content:center; gap:6px; white-space:nowrap; }}
    .tab-btn.active {{ background:#222c44; color:#ffffff; box-shadow:0 1px 4px rgba(0,0,0,0.35); }}
    .dot {{ width:7px; height:7px; border-radius:999px; background:#ff4d57; display:none; }}
    .dot.show {{ display:inline-block; }}
    .tab-count {{ font-size:11px; font-weight:700; background:#192030; color:#9fb0d6; padding:1px 6px; border-radius:999px; }}
    .tab-btn.active .tab-count {{ background:#314063; color:#e5ecff; }}
    .wrap {{ max-width:920px; margin:0 auto; padding:calc(66px + env(safe-area-inset-top)) 14px calc(92px + env(safe-area-inset-bottom)); }}
    .panel {{ display:none; }}
    .panel.active {{ display:block; }}
    .card {{ background:#151923; border:1px solid #252b3b; border-radius:14px; padding:14px; margin-bottom:14px; }}
    .card-hdr {{ display:flex; align-items:center; justify-content:space-between; gap:8px; margin-bottom:10px; }}
    h2 {{ margin:0; font-size:16px; font-weight:700; }}
    .search-row {{ display:flex; gap:8px; align-items:stretch; margin-bottom:10px; }}
    input {{ background:#0f121a; color:#e8ecf5; border:1px solid #2a3246; border-radius:10px; padding:9px 12px; font-size:16px; min-height:44px; color-scheme:dark; width:100%; }}
    input:focus {{ outline:2px solid #5b8cff55; border-color:#5b8cff; }}
    #q, #recQ {{ flex:1; min-width:0; }}
    .btn {{ background:#5b8cff; color:#fff; border:0; border-radius:10px; padding:0 14px; min-height:44px; font-size:14px; font-weight:650; cursor:pointer; display:inline-flex; align-items:center; justify-content:center; white-space:nowrap; }}
    .btn.secondary {{ background:#22293a; color:#d7def2; border:1px solid #2e374d; }}
    .btn.icon {{ width:44px; padding:0; font-size:17px; }}
    .pill-strip {{ display:flex; gap:8px; overflow-x:auto; -webkit-overflow-scrolling:touch; scrollbar-width:none; padding-bottom:2px; margin-bottom:10px; }}
    .pill-strip::-webkit-scrollbar {{ display:none; }}
    .pill {{ flex:0 0 auto; background:#0f121a; color:#b7c2da; border:1px solid #252b3b; padding:0 14px; min-height:38px; border-radius:999px; font-size:13px; font-weight:600; cursor:pointer; white-space:nowrap; }}
    .pill.active {{ background:#5b8cff; color:#fff; border-color:#5b8cff; }}
    .date-row {{ display:none; grid-template-columns:1fr 1fr; gap:8px; margin-bottom:10px; padding:10px; background:#0f131d; border:1px solid #22293a; border-radius:12px; }}
    .date-row.open {{ display:grid; }}
    .date-field {{ display:flex; flex-direction:column; gap:4px; }}
    .date-field label {{ font-size:11px; font-weight:700; color:#8b95ad; text-transform:uppercase; letter-spacing:0.04em; }}
    .date-actions {{ grid-column:1 / -1; display:flex; justify-content:flex-end; }}
    .meta-bar {{ display:flex; align-items:center; justify-content:space-between; font-size:12px; color:#8b95ad; margin-bottom:8px; }}
    .day-hdr {{ position:sticky; top:calc(56px + env(safe-area-inset-top)); z-index:5; font-size:12px; font-weight:700; text-transform:uppercase; letter-spacing:0.05em; color:#96aef2; background:#101521; border:1px solid #232b3e; border-radius:9px; padding:7px 11px; margin:14px 0 8px; }}
    .day-hdr:first-child {{ margin-top:2px; }}
    .item {{ border-top:1px solid #22293a; padding:11px 2px; font-size:15px; overflow-wrap:anywhere; }}
    .day-hdr + .item {{ border-top:0; padding-top:4px; }}
    .meta {{ display:flex; align-items:center; gap:7px; flex-wrap:wrap; color:#8b95ad; font-size:12px; margin-bottom:5px; }}
    .time-pill {{ background:#1d2436; color:#dbe4ff; padding:2px 8px; border-radius:6px; font-size:12px; font-weight:650; font-variant-numeric:tabular-nums; }}
    .badge {{ background:#22293a; color:#b7c2da; padding:2px 8px; border-radius:6px; font-size:11px; font-weight:650; }}
    .badge.mic_247 {{ background:#16362d; color:#4ee3ae; }}
    .badge.screen_activity {{ background:#1b2c4d; color:#8ab4ff; }}
    .badge.screen_recording {{ background:#1d2842; color:#84abff; }}
    .badge.cam_recording {{ background:#35261a; color:#ffb673; }}
    .item-title {{ font-weight:700; margin-bottom:3px; }}
    .txt {{ white-space:pre-wrap; line-height:1.5; color:#eef2fb; overflow-wrap:anywhere; }}
    .act-list {{ display:flex; flex-direction:column; gap:8px; margin-top:8px; }}
    .act-block {{ background:#0f1420; border:1px solid #222b3e; border-radius:10px; padding:10px 12px; }}
    .act-hdr {{ display:flex; align-items:center; gap:7px; flex-wrap:wrap; margin-bottom:5px; }}
    .act-ts {{ background:#1b2336; color:#9eb8ff; font-size:11px; font-weight:700; padding:2px 7px; border-radius:6px; font-variant-numeric:tabular-nums; }}
    .act-cat {{ background:#1a2b44; color:#8ec2ff; font-size:11px; font-weight:650; padding:2px 8px; border-radius:6px; }}
    .act-body {{ font-size:14px; line-height:1.5; color:#e4eaf7; white-space:pre-wrap; overflow-wrap:anywhere; }}
    .act-audio {{ margin-top:8px; background:#122420; border:1px solid #1f4d3f; border-radius:10px; padding:9px 12px; font-size:14px; color:#d8f5ea; }}
    .act-audio-lbl {{ font-size:11px; font-weight:700; text-transform:uppercase; letter-spacing:0.04em; color:#5ee7b7; margin-bottom:3px; }}
    .sum-card {{ background:#0f1420; border:1px solid #222b3e; border-radius:12px; padding:12px 14px; margin-top:6px; }}
    .sum-lead {{ font-size:14.5px; font-weight:600; line-height:1.5; color:#eef2fb; margin-bottom:8px; }}
    .sum-list {{ margin:0; padding-left:18px; display:flex; flex-direction:column; gap:6px; }}
    .sum-list li {{ font-size:14px; line-height:1.48; color:#d5ddef; }}
    .sub {{ color:#b7c2da; font-size:13px; margin-top:6px; line-height:1.45; overflow-wrap:anywhere; }}
    .empty {{ color:#8b95ad; font-size:14px; padding:18px 4px; text-align:center; }}
    .muted {{ color:#8b95ad; font-size:13px; }}
    img.screen {{ max-width:100%; width:auto; max-height:68vh; object-fit:contain; border-radius:12px; border:1px solid #252b3b; display:block; margin:10px auto 0; background:#090b10; }}
    .drive-grid {{ display:grid; grid-template-columns:1fr; gap:8px; margin-bottom:14px; }}
    .drive-btn {{ width:100%; font-size:13px; padding:0 10px; }}
    .rec-card {{ border-top:1px solid #22293a; padding:12px 0; }}
    .rec-card:first-child {{ border-top:0; padding-top:2px; }}
    .rec-name {{ font-size:14px; font-weight:650; overflow-wrap:anywhere; }}
    .btn-link {{ display:inline-flex; align-items:center; justify-content:center; margin-top:8px; padding:8px 12px; min-height:38px; border-radius:9px; background:#1c2740; color:#8cb0ff; font-size:13px; font-weight:650; border:1px solid #2d406b; }}
    @media (min-width:760px) {{
      .topbar {{ padding:12px 20px; }}
      .bottom-nav {{ padding:10px 20px calc(10px + env(safe-area-inset-bottom)); }}
      .wrap {{ padding:76px 20px 96px; }}
      .day-hdr {{ top:60px; }}
    }}
    @media (max-width:420px) {{
      .drive-grid {{ grid-template-columns:1fr; }}
      .brand {{ font-size:18px; }}
    }}
    .tab-btn {{ font-size:13px; padding:9px 4px; }}
    .acc {{ background:#10141e; border:1px solid #242c40; border-radius:12px; margin-bottom:10px; overflow:hidden; }}
    .acc summary {{ list-style:none; cursor:pointer; padding:12px 14px; font-weight:650; font-size:14px; display:flex; align-items:center; justify-content:space-between; }}
    .acc summary::-webkit-details-marker {{ display:none; }}
    .acc-body {{ padding:0 14px 14px; display:flex; flex-direction:column; gap:8px; }}
    .acc-body label {{ font-size:11px; font-weight:700; color:#8b95ad; text-transform:uppercase; letter-spacing:0.04em; margin-top:2px; }}
    .acc-body select {{ background:#0f121a; color:#e8ecf5; border:1px solid #2a3246; border-radius:10px; padding:9px 12px; font-size:16px; min-height:44px; width:100%; }}
    .dev-card {{ border-top:1px solid #22293a; padding:12px 0; display:flex; flex-direction:column; gap:8px; }}
    .dev-card:first-child {{ border-top:0; padding-top:2px; }}
    .dev-top {{ display:flex; align-items:center; justify-content:space-between; gap:8px; flex-wrap:wrap; }}
    .dev-name {{ font-size:15px; font-weight:650; }}
    .dev-actions {{ display:flex; gap:7px; flex-wrap:wrap; }}
    .dev-actions .btn {{ min-height:38px; padding:0 13px; font-size:13px; }}
    .btn.danger {{ background:#3a1b20; color:#ff8b92; border:1px solid #632830; }}
    .msg-box {{ font-size:13px; padding:9px 12px; border-radius:10px; background:#101521; border:1px solid #24304a; color:#d7def2; margin-top:8px; display:none; overflow-wrap:anywhere; }}
    .msg-box.ok {{ border-color:#1f5747; background:#122c24; color:#64e8bb; display:block; }}
    .msg-box.err {{ border-color:#6d232b; background:#34161a; color:#ff969c; display:block; }}
    .awake-btn {{ cursor:pointer; font:inherit; border:1px solid #2b3550; }}
  </style>
</head>
<body>
  <header class="topbar">
    <div class="topbar-inner">
      <div class="brand-row">
        <div class="brand">Cortex</div>
        <div class="stats">
          <button type="button" id="btnAwake" class="stat-pill awake-btn" onclick="toggleWakeLock()">Awake: Off</button>
          <span id="pillScreen" class="stat-pill {'live' if s_on else ''}">{'Screen LIVE' if s_on else 'Screen Off'}</span>
          {drive_pill}
        </div>
      </div>
    </div>
  </header>

  <main class="wrap">
    <section id="tab-memory" class="panel active">
      <div class="card">
        <div class="search-row">
          <input id="q" type="search" enterkeyhint="search" placeholder="Search memories &amp; screen activity..." onkeydown="if(event.key==='Enter'){{event.target.blur();loadMems();}}" />
          <button type="button" class="btn" onclick="loadMems()">Go</button>
          <button type="button" class="btn secondary icon" aria-label="Refresh" onclick="loadMems()">&#x21bb;</button>
        </div>
        <div class="pill-strip" id="presets">
          <button type="button" class="pill active" data-preset="all" onclick="setPreset('all')">All</button>
          <button type="button" class="pill" data-preset="today" onclick="setPreset('today')">Today</button>
          <button type="button" class="pill" data-preset="yesterday" onclick="setPreset('yesterday')">Yesterday</button>
          <button type="button" class="pill" data-preset="7d" onclick="setPreset('7d')">7 Days</button>
          <button type="button" class="pill" data-preset="30d" onclick="setPreset('30d')">30 Days</button>
          <button type="button" class="pill" id="customToggle" onclick="toggleDates()">Dates</button>
        </div>
        <div class="date-row" id="dateRangeRow">
          <div class="date-field">
            <label for="fromDate">From</label>
            <input type="date" id="fromDate" onchange="onCustomDate()" />
          </div>
          <div class="date-field">
            <label for="toDate">To</label>
            <input type="date" id="toDate" onchange="onCustomDate()" />
          </div>
          <div class="date-actions">
            <button type="button" class="btn secondary" style="min-height:36px;padding:0 12px;font-size:12px;" onclick="clearFilters()">Clear Filters</button>
          </div>
        </div>
        <div class="meta-bar">
          <span id="memCount">Loading...</span>
          <span id="activeFilterLabel"></span>
        </div>
        <div id="mems">{mem_rows}</div>
      </div>
    </section>

    <section id="tab-live" class="panel">
      <div class="card">
        <div class="card-hdr">
          <h2>Live Screen (/live)</h2>
          <span id="screenStatusLabel" class="stat-pill {'live' if s_on else ''}">{'LIVE' if s_on else 'Offline'}</span>
        </div>
        <img id="screen" class="screen" src="/screen/latest.jpg?token={tok_q}&t={int(time.time())}" onerror="this.style.display='none'" />
        <div id="screenHint" class="muted" style="margin-top:8px;text-align:center;">Updates every 2s while Streamlabs is broadcasting.</div>
      </div>
      <div class="card">
        <div class="card-hdr">
          <h2>Live Camera (/cam)</h2>
          <span id="camStatusLabel" class="stat-pill {'live' if c_on else ''}">{'LIVE' if c_on else 'Offline'}</span>
        </div>
        <img id="cam" class="screen" src="/cam/latest.jpg?token={tok_q}&t={int(time.time())}" onerror="this.style.display='none'" />
        <div class="muted" style="margin-top:8px;text-align:center;">Shows live camera frames when streaming to /cam.</div>
      </div>
    </section>

    <section id="tab-home" class="panel">
      <div class="card">
        <div class="card-hdr">
          <h2>Wake Word &amp; Test</h2>
          <span class="badge mic_247">Local Voice</span>
        </div>
        <div class="search-row">
          <input id="wakeWordInput" type="text" placeholder="Wake word (e.g. cortex)" />
          <button type="button" class="btn" onclick="saveWakeWord()">Save</button>
        </div>
        <div class="muted" style="margin-bottom:10px;">Say e.g. <b>"Cortex, turn off the living room lights"</b> or <b>"Cortex, open blinds"</b>.</div>
        <div class="search-row" style="margin-bottom:0;">
          <input id="cmdTestInput" type="text" placeholder="Test command (e.g. Cortex, turn on desk lamp)" onkeydown="if(event.key==='Enter')runTestCmd()" />
          <button type="button" class="btn secondary" onclick="runTestCmd()">Run</button>
        </div>
        <div id="homeMsg" class="msg-box"></div>
      </div>

      <div class="card">
        <div class="card-hdr">
          <h2>My Devices</h2>
          <button type="button" class="btn secondary" style="min-height:36px;padding:0 11px;font-size:12px;" onclick="loadHome()">Refresh</button>
        </div>
        <div id="homeDevices"><div class="empty">Loading devices...</div></div>
      </div>

      <div class="card">
        <div class="card-hdr"><h2>Connect Smart Home</h2></div>

        <details class="acc">
          <summary><span>SwitchBot</span><span id="stSwitchbot" class="stat-pill">Not set</span></summary>
          <div class="acc-body">
            <div class="muted">SwitchBot app &rarr; Profile &rarr; Preferences &rarr; tap App Version 10x &rarr; Developer Options.</div>
            <label>Token</label>
            <input id="sbToken" type="password" placeholder="SwitchBot token" autocomplete="off" />
            <label>Secret</label>
            <input id="sbSecret" type="password" placeholder="SwitchBot secret" autocomplete="off" />
            <button type="button" class="btn" onclick="saveAndDiscover('switchbot')">Save &amp; Discover SwitchBot</button>
          </div>
        </details>

        <details class="acc">
          <summary><span>Tuya / Lloyd&#39;s Smart (Bulbs + Blinds)</span><span id="stTuya" class="stat-pill">Not set</span></summary>
          <div class="acc-body">
            <div class="muted">One Tuya IoT Cloud project controls both your Tuya blinds and Lloyd&#39;s Smart bulbs.</div>
            <label>Region</label>
            <select id="tuyaRegion">
              <option value="us">Americas (US)</option>
              <option value="eu">Europe (EU)</option>
              <option value="in">India (IN)</option>
              <option value="cn">China (CN)</option>
            </select>
            <label>Access ID</label>
            <input id="tuyaId" type="text" placeholder="Tuya Access ID / Client ID" autocomplete="off" />
            <label>Access Secret</label>
            <input id="tuyaSecret" type="password" placeholder="Tuya Access Secret" autocomplete="off" />
            <label>User UID</label>
            <input id="tuyaUid" type="text" placeholder="Linked Smart Life / Lloyd's UID" autocomplete="off" />
            <button type="button" class="btn" onclick="saveAndDiscover('tuya')">Save &amp; Discover Tuya / Lloyd&#39;s</button>
          </div>
        </details>

        <details class="acc">
          <summary><span>TP-Link Kasa (Plugs / Bulbs)</span><span id="stKasa" class="stat-pill">Not set</span></summary>
          <div class="acc-body">
            <label>Kasa Email</label>
            <input id="kasaEmail" type="email" placeholder="you@example.com" autocomplete="off" />
            <label>Kasa Password</label>
            <input id="kasaPass" type="password" placeholder="Kasa password" autocomplete="off" />
            <button type="button" class="btn" onclick="saveAndDiscover('kasa')">Save &amp; Discover Kasa</button>
          </div>
        </details>

        <details class="acc">
          <summary><span>Custom / Alexa Routine Webhook</span><span class="stat-pill on">Ready</span></summary>
          <div class="acc-body">
            <div class="muted">Works with Voice Monkey (Alexa), IFTTT, Home Assistant, or any HTTP URL.</div>
            <label>Device / Routine Name</label>
            <input id="whName" type="text" placeholder="e.g. Movie Night" />
            <label>Aliases (optional, comma-separated)</label>
            <input id="whAliases" type="text" placeholder="e.g. living room lamp, big light" />
            <label>Type</label>
            <select id="whType">
              <option value="switch">Switch / Routine</option>
              <option value="light">Light / Bulb</option>
              <option value="plug">Plug</option>
              <option value="blind">Blind / Curtain</option>
              <option value="bot">Button / Bot</option>
            </select>
            <label>On / Open / Trigger URL</label>
            <input id="whOnUrl" type="url" placeholder="https://..." />
            <label>Off / Close URL (optional)</label>
            <input id="whOffUrl" type="url" placeholder="https://..." />
            <button type="button" class="btn" onclick="addWebhookDevice()">Add Webhook Device</button>
          </div>
        </details>
      </div>

      <div class="card">
        <div class="card-hdr"><h2>Recent Commands</h2></div>
        <div id="homeLogs"><div class="empty">No smart home commands yet.</div></div>
      </div>
    </section>

    <section id="tab-recordings" class="panel">
      <div class="card">
        <div class="card-hdr">
          <h2>Recordings &amp; Drive</h2>
        </div>
        {drive_shortcuts}
        <div class="search-row">
          <input id="recQ" type="search" enterkeyhint="search" placeholder="Search filenames &amp; transcripts..." onkeydown="if(event.key==='Enter'){{event.target.blur();loadRecs();}}" />
          <button type="button" class="btn" onclick="loadRecs()">Go</button>
          <button type="button" class="btn secondary icon" aria-label="Refresh" onclick="loadRecs()">&#x21bb;</button>
        </div>
        <div class="pill-strip" id="recPresets">
          <button type="button" class="pill active" data-preset="all" onclick="setRecPreset('all')">All</button>
          <button type="button" class="pill" data-preset="today" onclick="setRecPreset('today')">Today</button>
          <button type="button" class="pill" data-preset="yesterday" onclick="setRecPreset('yesterday')">Yesterday</button>
          <button type="button" class="pill" data-preset="7d" onclick="setRecPreset('7d')">7 Days</button>
          <button type="button" class="pill" data-preset="30d" onclick="setRecPreset('30d')">30 Days</button>
          <button type="button" class="pill" id="recCustomToggle" onclick="toggleRecDates()">Dates</button>
        </div>
        <div class="date-row" id="recDateRangeRow">
          <div class="date-field">
            <label for="recFromDate">From</label>
            <input type="date" id="recFromDate" onchange="onRecCustomDate()" />
          </div>
          <div class="date-field">
            <label for="recToDate">To</label>
            <input type="date" id="recToDate" onchange="onRecCustomDate()" />
          </div>
          <div class="date-actions">
            <button type="button" class="btn secondary" style="min-height:36px;padding:0 12px;font-size:12px;" onclick="clearRecFilters()">Clear Filters</button>
          </div>
        </div>
        <div class="meta-bar">
          <span id="recCount">{rec_count} saved</span>
          <span id="recActiveFilterLabel"></span>
        </div>
        <div id="recs">{rec_rows}</div>
      </div>
    </section>
  </main>

  <nav class="bottom-nav" aria-label="Views">
    <div class="bottom-nav-inner">
      <div class="tabs">
        <button type="button" class="tab-btn active" data-tab="memory" onclick="showTab('memory')">Memory</button>
        <button type="button" class="tab-btn" data-tab="live" onclick="showTab('live')">Live <span id="liveDot" class="{live_dot_cls}"></span></button>
        <button type="button" class="tab-btn" data-tab="home" onclick="showTab('home')">Home</button>
        <button type="button" class="tab-btn" data-tab="recordings" onclick="showTab('recordings')">Videos <span class="tab-count" id="recTabCount">{rec_count}</span></button>
      </div>
    </div>
  </nav>

  <script>
    const tok = "{tok_q}";
    const fmtFull = new Intl.DateTimeFormat(undefined, {{ month:"short", day:"numeric", year:"numeric", hour:"numeric", minute:"2-digit" }});
    const fmtTime = new Intl.DateTimeFormat(undefined, {{ hour:"numeric", minute:"2-digit" }});
    const fmtDay = new Intl.DateTimeFormat(undefined, {{ weekday:"short", month:"short", day:"numeric", year:"numeric" }});
    const SRC_LABELS = {{
      mic_247: "24/7 Mic",
      screen_activity: "Screen Activity",
      screen_recording: "Screen",
      cam_recording: "Camera",
      note: "Note",
      omi_transcript: "Transcript",
      omi_memory: "Memory",
      omi_audio: "Audio",
    }};

    function showTab(name) {{
      document.querySelectorAll(".tab-btn").forEach(b => b.classList.toggle("active", b.dataset.tab === name));
      document.querySelectorAll(".panel").forEach(p => p.classList.toggle("active", p.id === "tab-" + name));
      if (name === "live") pollHealth();
      if (name === "home") loadHome();
      if (name === "recordings") loadRecs();
    }}

    function toggleDates() {{
      const row = document.getElementById("dateRangeRow");
      const open = row.classList.toggle("open");
      document.getElementById("customToggle").classList.toggle("active", open && !activePreset);
    }}

    function esc(s) {{
      return String(s || "").replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
    }}

    function parseIso(iso) {{
      const d = new Date(iso);
      return isNaN(d.getTime()) ? null : d;
    }}

    function localDateKey(d) {{
      const y = d.getFullYear();
      const m = String(d.getMonth() + 1).padStart(2, "0");
      const day = String(d.getDate()).padStart(2, "0");
      return `${{y}}-${{m}}-${{day}}`;
    }}

    function dayHeaderLabel(d) {{
      const now = new Date();
      const todayKey = localDateKey(now);
      const yest = new Date(now.getFullYear(), now.getMonth(), now.getDate() - 1);
      const yestKey = localDateKey(yest);
      const key = localDateKey(d);
      const pretty = fmtDay.format(d);
      if (key === todayKey) return `Today · ${{pretty}}`;
      if (key === yestKey) return `Yesterday · ${{pretty}}`;
      return pretty;
    }}

    function formatStaticTimestamps() {{
      document.querySelectorAll(".ts[data-iso]").forEach(el => {{
        const d = parseIso(el.dataset.iso);
        if (d) {{
          el.textContent = fmtFull.format(d);
          el.title = el.dataset.iso;
        }}
      }});
    }}

    let activePreset = "all";

    function highlightPreset(preset) {{
      activePreset = preset;
      document.querySelectorAll("#presets .pill[data-preset]").forEach(btn => {{
        btn.classList.toggle("active", btn.dataset.preset === preset);
      }});
      const hasCustom = !preset && (document.getElementById("fromDate").value || document.getElementById("toDate").value);
      document.getElementById("customToggle").classList.toggle("active", !!hasCustom);
      const lbl = document.getElementById("activeFilterLabel");
      if (preset && preset !== "all") {{
        lbl.textContent = preset === "7d" ? "Last 7 days" : preset === "30d" ? "Last 30 days" : preset[0].toUpperCase() + preset.slice(1);
      }} else if (hasCustom) {{
        lbl.textContent = "Custom dates";
      }} else {{
        lbl.textContent = "";
      }}
    }}

    function setPreset(preset) {{
      const now = new Date();
      const todayStr = localDateKey(now);
      const fromEl = document.getElementById("fromDate");
      const toEl = document.getElementById("toDate");
      if (preset === "all") {{
        fromEl.value = "";
        toEl.value = "";
        document.getElementById("dateRangeRow").classList.remove("open");
      }} else if (preset === "today") {{
        fromEl.value = todayStr;
        toEl.value = todayStr;
      }} else if (preset === "yesterday") {{
        const y = new Date(now.getFullYear(), now.getMonth(), now.getDate() - 1);
        const ys = localDateKey(y);
        fromEl.value = ys;
        toEl.value = ys;
      }} else if (preset === "7d") {{
        const s = new Date(now.getFullYear(), now.getMonth(), now.getDate() - 6);
        fromEl.value = localDateKey(s);
        toEl.value = todayStr;
      }} else if (preset === "30d") {{
        const s = new Date(now.getFullYear(), now.getMonth(), now.getDate() - 29);
        fromEl.value = localDateKey(s);
        toEl.value = todayStr;
      }}
      highlightPreset(preset);
      loadMems();
    }}

    function onCustomDate() {{
      highlightPreset("");
      loadMems();
    }}

    function clearFilters() {{
      document.getElementById("q").value = "";
      setPreset("all");
    }}

    function localDayBoundaryIso(dateStr, endOfDay) {{
      if (!dateStr) return "";
      const [y, m, d] = dateStr.split("-").map(Number);
      if (!y || !m || !d) return "";
      const dt = endOfDay
        ? new Date(y, m - 1, d, 23, 59, 59, 999)
        : new Date(y, m - 1, d, 0, 0, 0, 0);
      return dt.toISOString();
    }}

    function renderMemoryBody(text) {{
      const raw = String(text || "");
      let mainPart = raw;
      let audioPart = "";
      const marker = "\\n\\nSpoken audio:";
      const audIdx = raw.indexOf(marker);
      if (audIdx !== -1) {{
        mainPart = raw.slice(0, audIdx).trim();
        audioPart = raw.slice(audIdx + marker.length).trim();
      }}
      const chunks = mainPart.split(/\\n{{2,}}/).map(s => s.trim()).filter(Boolean);
      const blockRe = /^\\[(\\d{{2}}:\\d{{2}})\\s*\\|\\s*([^\\]]+)\\]\\n([\\s\\S]+)$/;
      const parsedBlocks = chunks.map(ch => ch.match(blockRe));
      const allLines = mainPart.split(/\\n/).map(s => s.trim()).filter(Boolean);
      const bulletLines = allLines.filter(l => /^[•\\-]\\s+/.test(l));
      const leadLines = allLines.filter(l => !/^[•\\-]\\s+/.test(l));
      let htmlBody = "";
      if (parsedBlocks.length && parsedBlocks.every(Boolean)) {{
        htmlBody = '<div class="act-list">' + parsedBlocks.map(m =>
          `<div class="act-block">` +
          `<div class="act-hdr"><span class="act-ts">${{esc(m[1])}}</span><span class="act-cat">${{esc(m[2].trim())}}</span></div>` +
          `<div class="act-body">${{esc(m[3].trim())}}</div>` +
          `</div>`
        ).join("") + '</div>';
      }} else if (bulletLines.length) {{
        htmlBody =
          `<div class="sum-card">` +
          (leadLines.length ? `<div class="sum-lead">${{esc(leadLines.join(" "))}}</div>` : "") +
          `<ul class="sum-list">` +
          bulletLines.map(b => `<li>${{esc(b.replace(/^[•\\-]\\s+/, ""))}}</li>`).join("") +
          `</ul></div>`;
      }} else {{
        htmlBody = `<div class="txt">${{esc(mainPart.slice(0, 2600))}}</div>`;
      }}
      if (audioPart) {{
        htmlBody += `<div class="act-audio"><div class="act-audio-lbl">Spoken audio</div><div class="act-body">${{esc(audioPart)}}</div></div>`;
      }}
      return htmlBody;
    }}

    async function loadMems() {{
      const q = document.getElementById("q").value.trim();
      const fromStr = document.getElementById("fromDate").value;
      const toStr = document.getElementById("toDate").value;
      const params = new URLSearchParams({{ token: tok, limit: "100" }});
      if (q) params.set("q", q);
      const fromIso = localDayBoundaryIso(fromStr, false);
      const toIso = localDayBoundaryIso(toStr, true);
      if (fromIso) params.set("from_ts", fromIso);
      if (toIso) params.set("to_ts", toIso);

      const el = document.getElementById("mems");
      const cntEl = document.getElementById("memCount");
      try {{
        const r = await fetch("/memory/search?" + params.toString());
        const d = await r.json();
        const items = d.items || [];
        cntEl.textContent = items.length === 1 ? "1 entry" : `${{items.length}} entries`;
        if (!items.length) {{
          el.innerHTML = '<div class="empty">No memories match these filters.</div>';
          return;
        }}
        let htmlOut = "";
        let lastDayKey = "";
        for (const m of items) {{
          const dt = parseIso(m.created_at);
          const dk = dt ? localDateKey(dt) : "unknown";
          if (dk !== lastDayKey) {{
            lastDayKey = dk;
            htmlOut += `<div class="day-hdr">${{esc(dt ? dayHeaderLabel(dt) : "Unknown Date")}}</div>`;
          }}
          const timeStr = dt ? fmtTime.format(dt) : esc(m.created_at);
          const fullTitle = dt ? fmtFull.format(dt) : esc(m.created_at);
          const srcCls = esc(m.source || "");
          const srcLbl = esc(SRC_LABELS[m.source] || m.source || "note");
          htmlOut +=
            `<div class="item">` +
            `<div class="meta">` +
            `<span class="time-pill" title="${{esc(fullTitle)}}">${{esc(timeStr)}}</span>` +
            `<span class="badge ${{srcCls}}">${{srcLbl}}</span>` +
            (m.speaker ? `<span>${{esc(m.speaker)}}</span>` : "") +
            `</div>` +
            (m.title ? `<div class="item-title">${{esc(m.title)}}</div>` : "") +
            renderMemoryBody(m.text || "") +
            `</div>`;
        }}
        el.innerHTML = htmlOut;
      }} catch (err) {{
        el.innerHTML = '<div class="empty">Failed to load memories.</div>';
      }}
    }}

    let activeRecPreset = "all";

    function toggleRecDates() {{
      const row = document.getElementById("recDateRangeRow");
      const open = row.classList.toggle("open");
      document.getElementById("recCustomToggle").classList.toggle("active", open && !activeRecPreset);
    }}

    function highlightRecPreset(preset) {{
      activeRecPreset = preset;
      document.querySelectorAll("#recPresets .pill[data-preset]").forEach(btn => {{
        btn.classList.toggle("active", btn.dataset.preset === preset);
      }});
      const hasCustom = !preset && (document.getElementById("recFromDate").value || document.getElementById("recToDate").value);
      document.getElementById("recCustomToggle").classList.toggle("active", !!hasCustom);
      const lbl = document.getElementById("recActiveFilterLabel");
      if (preset && preset !== "all") {{
        lbl.textContent = preset === "7d" ? "Last 7 days" : preset === "30d" ? "Last 30 days" : preset[0].toUpperCase() + preset.slice(1);
      }} else if (hasCustom) {{
        lbl.textContent = "Custom dates";
      }} else {{
        lbl.textContent = "";
      }}
    }}

    function setRecPreset(preset) {{
      const now = new Date();
      const todayStr = localDateKey(now);
      const fromEl = document.getElementById("recFromDate");
      const toEl = document.getElementById("recToDate");
      if (preset === "all") {{
        fromEl.value = "";
        toEl.value = "";
        document.getElementById("recDateRangeRow").classList.remove("open");
      }} else if (preset === "today") {{
        fromEl.value = todayStr;
        toEl.value = todayStr;
      }} else if (preset === "yesterday") {{
        const y = new Date(now.getFullYear(), now.getMonth(), now.getDate() - 1);
        const ys = localDateKey(y);
        fromEl.value = ys;
        toEl.value = ys;
      }} else if (preset === "7d") {{
        const s = new Date(now.getFullYear(), now.getMonth(), now.getDate() - 6);
        fromEl.value = localDateKey(s);
        toEl.value = todayStr;
      }} else if (preset === "30d") {{
        const s = new Date(now.getFullYear(), now.getMonth(), now.getDate() - 29);
        fromEl.value = localDateKey(s);
        toEl.value = todayStr;
      }}
      highlightRecPreset(preset);
      loadRecs();
    }}

    function onRecCustomDate() {{
      highlightRecPreset("");
      loadRecs();
    }}

    function clearRecFilters() {{
      document.getElementById("recQ").value = "";
      setRecPreset("all");
    }}

    async function loadRecs() {{
      const q = document.getElementById("recQ").value.trim();
      const fromStr = document.getElementById("recFromDate").value;
      const toStr = document.getElementById("recToDate").value;
      const params = new URLSearchParams({{ token: tok, limit: "100" }});
      if (q) params.set("q", q);
      const fromIso = localDayBoundaryIso(fromStr, false);
      const toIso = localDayBoundaryIso(toStr, true);
      if (fromIso) params.set("from_ts", fromIso);
      if (toIso) params.set("to_ts", toIso);

      const el = document.getElementById("recs");
      const cntEl = document.getElementById("recCount");
      try {{
        const r = await fetch("/recordings?" + params.toString());
        const d = await r.json();
        const items = d.items || [];
        cntEl.textContent = items.length === 1 ? "1 video" : `${{items.length}} videos`;
        if (!q && !fromStr && !toStr) {{
          const tc = document.getElementById("recTabCount");
          if (tc) tc.textContent = String(items.length);
        }}
        if (!items.length) {{
          el.innerHTML = '<div class="empty">No recordings match these filters.</div>';
          return;
        }}
        let htmlOut = "";
        let lastDayKey = "";
        for (const rec of items) {{
          const dt = parseIso(rec.created_at);
          const dk = dt ? localDateKey(dt) : "unknown";
          if (dk !== lastDayKey) {{
            lastDayKey = dk;
            htmlOut += `<div class="day-hdr">${{esc(dt ? dayHeaderLabel(dt) : "Unknown Date")}}</div>`;
          }}
          const timeStr = dt ? fmtTime.format(dt) : esc(rec.created_at);
          const fullTitle = dt ? fmtFull.format(dt) : esc(rec.created_at);
          const dur = `${{Math.round(Number(rec.duration_sec || 0))}}s`;
          const mb = `${{(Number(rec.size_bytes || 0) / 1024 / 1024).toFixed(1)}} MB`;
          const isOk = rec.status === "uploaded" || rec.status === "uploaded_private";
          const stLbl = rec.status === "uploaded_private" ? "saved privately" : (rec.status || "");
          const driveLink = (rec.gdrive_url && rec.status !== "uploaded_private")
            ? `<a class="btn-link" href="${{esc(rec.gdrive_url)}}" target="_blank" rel="noopener">Open in Google Drive</a>`
            : "";
          const tx = rec.transcript_text ? `<div class="sub">${{esc(rec.transcript_text.slice(0, 280))}}</div>` : "";
          htmlOut +=
            `<div class="rec-card">` +
            `<div class="meta">` +
            `<span class="time-pill" title="${{esc(fullTitle)}}">${{esc(timeStr)}}</span>` +
            `<span class="badge">${{esc(dur)}}</span>` +
            `<span class="badge">${{esc(mb)}}</span>` +
            `<span class="badge ${{isOk ? "mic_247" : ""}}">${{esc(stLbl)}}</span>` +
            `</div>` +
            `<div class="rec-name">${{esc(rec.filename || "")}}</div>` +
            tx +
            driveLink +
            `</div>`;
        }}
        el.innerHTML = htmlOut;
      }} catch (err) {{
        el.innerHTML = '<div class="empty">Failed to load recordings.</div>';
      }}
    }}

    function refreshImg(id, path) {{
      const img = document.getElementById(id);
      if (!img) return;
      const next = new Image();
      next.onload = () => {{ img.src = next.src; img.style.display = "block"; }};
      next.src = path + "?token=" + tok + "&t=" + Date.now();
    }}

    function setPill(id, on, onText, offText) {{
      const el = document.getElementById(id);
      if (!el) return;
      el.textContent = on ? onText : offText;
      el.classList.toggle("live", !!on);
    }}

    let wakeLock = null;
    let wakeWanted = false;
    function renderWakeBtn(msg) {{
      const b = document.getElementById("btnAwake");
      if (!b) return;
      const on = !!wakeLock;
      b.textContent = msg || (on ? "Awake: ON" : "Awake: Off");
      b.classList.toggle("on", on);
    }}
    async function acquireWakeLock() {{
      if (!("wakeLock" in navigator)) {{
        renderWakeBtn("Awake: N/A");
        return false;
      }}
      try {{
        wakeLock = await navigator.wakeLock.request("screen");
        wakeLock.addEventListener("release", () => {{ wakeLock = null; renderWakeBtn(); }});
        renderWakeBtn();
        return true;
      }} catch (e) {{
        wakeLock = null;
        renderWakeBtn();
        return false;
      }}
    }}
    async function toggleWakeLock() {{
      if (wakeLock || wakeWanted) {{
        wakeWanted = false;
        try {{ if (wakeLock) await wakeLock.release(); }} catch (e) {{}}
        wakeLock = null;
        renderWakeBtn();
      }} else {{
        wakeWanted = true;
        const ok = await acquireWakeLock();
        if (!ok) wakeWanted = false;
      }}
    }}
    document.addEventListener("visibilitychange", () => {{
      if (document.visibilityState === "visible" && wakeWanted && !wakeLock) acquireWakeLock();
    }});

    async function pollHealth() {{
      try {{
        const r = await fetch("/health");
        const h = await r.json();
        setPill("pillScreen", !!h.streaming_screen, "Screen LIVE", "Screen Off");
        setPill("screenStatusLabel", !!h.streaming_screen, "LIVE", "Offline");
        setPill("camStatusLabel", !!h.streaming_cam, "LIVE", "Offline");
        const dot = document.getElementById("liveDot");
        if (dot) dot.classList.toggle("show", !!(h.streaming_screen || h.streaming_cam));
        if (h.streaming_screen) refreshImg("screen", "/screen/latest.jpg");
        if (h.streaming_cam) refreshImg("cam", "/cam/latest.jpg");
      }} catch (e) {{}}
    }}


    function showHomeMsg(text, ok) {{
      const el = document.getElementById("homeMsg");
      if (!el) return;
      el.textContent = text;
      el.className = "msg-box " + (ok ? "ok" : "err");
    }}

    function setProvBadge(id, ok) {{
      const el = document.getElementById(id);
      if (!el) return;
      el.textContent = ok ? "Connected" : "Not set";
      el.classList.toggle("on", !!ok);
    }}

    async function loadHome() {{
      try {{
        const r = await fetch("/smarthome/state?token=" + tok);
        const d = await r.json();
        const ww = document.getElementById("wakeWordInput");
        if (ww && document.activeElement !== ww) ww.value = d.wake_word || "cortex";
        const prov = d.providers || {{}};
        setProvBadge("stSwitchbot", prov.switchbot && prov.switchbot.configured);
        setProvBadge("stTuya", prov.tuya && prov.tuya.configured);
        setProvBadge("stKasa", prov.kasa && prov.kasa.configured);
        if (prov.tuya) {{
          if (prov.tuya.region) document.getElementById("tuyaRegion").value = prov.tuya.region;
          if (prov.tuya.uid && !document.getElementById("tuyaUid").value) document.getElementById("tuyaUid").value = prov.tuya.uid;
        }}
        if (prov.kasa && prov.kasa.email && !document.getElementById("kasaEmail").value) {{
          document.getElementById("kasaEmail").value = prov.kasa.email;
        }}

        const devsEl = document.getElementById("homeDevices");
        const devs = d.devices || [];
        if (!devs.length) {{
          devsEl.innerHTML = '<div class="empty">No devices yet. Connect a provider below to discover them.</div>';
        }} else {{
          devsEl.innerHTML = devs.map(dev => {{
            const isBlind = dev.device_type === "blind" || dev.device_type === "curtain";
            const isBot = dev.device_type === "bot";
            const btns = isBlind
              ? `<button class="btn" onclick="devAct(${{dev.id}},'open')">Open</button><button class="btn secondary" onclick="devAct(${{dev.id}},'stop')">Stop</button><button class="btn secondary" onclick="devAct(${{dev.id}},'close')">Close</button>`
              : isBot
                ? `<button class="btn" onclick="devAct(${{dev.id}},'press')">Press</button><button class="btn secondary" onclick="devAct(${{dev.id}},'on')">On</button><button class="btn secondary" onclick="devAct(${{dev.id}},'off')">Off</button>`
                : `<button class="btn" onclick="devAct(${{dev.id}},'on')">On</button><button class="btn secondary" onclick="devAct(${{dev.id}},'off')">Off</button>`;
            return `<div class="dev-card">` +
              `<div class="dev-top"><span class="dev-name">${{esc(dev.name)}}</span><span><span class="badge">${{esc(dev.provider)}}</span> <span class="badge">${{esc(dev.device_type)}}</span></span></div>` +
              `<div class="dev-actions">${{btns}}<button class="btn danger" style="margin-left:auto;" onclick="delDev(${{dev.id}})">Remove</button></div>` +
              `</div>`;
          }}).join("");
        }}

        const logsEl = document.getElementById("homeLogs");
        const logs = d.logs || [];
        if (!logs.length) {{
          logsEl.innerHTML = '<div class="empty">No smart home commands yet.</div>';
        }} else {{
          logsEl.innerHTML = logs.map(l => {{
            const dt = parseIso(l.created_at);
            const tStr = dt ? fmtFull.format(dt) : esc(l.created_at);
            return `<div class="item">` +
              `<div class="meta"><span class="time-pill">${{esc(tStr)}}</span><span class="badge ${{l.ok ? 'mic_247' : ''}}">${{l.ok ? 'OK' : 'Failed'}}</span>${{l.device_name ? `<span>${{esc(l.device_name)}}</span>` : ''}}${{l.action ? `<span class="badge">${{esc(l.action)}}</span>` : ''}}</div>` +
              `<div class="sub">${{esc(l.transcript || l.command)}} &mdash; ${{esc(l.detail)}}</div>` +
              `</div>`;
          }}).join("");
        }}
      }} catch (e) {{
        showHomeMsg("Failed to load smart home state.", false);
      }}
    }}

    async function saveWakeWord() {{
      const ww = document.getElementById("wakeWordInput").value.trim();
      if (!ww) return;
      const r = await fetch("/smarthome/config?token=" + tok, {{
        method: "POST",
        headers: {{ "Content-Type": "application/json" }},
        body: JSON.stringify({{ wake_word: ww }}),
      }});
      const d = await r.json();
      showHomeMsg(d.ok ? `Wake word saved: "${{d.wake_word}}"` : "Failed to save wake word.", !!d.ok);
    }}

    async function runTestCmd() {{
      const txt = document.getElementById("cmdTestInput").value.trim();
      if (!txt) return;
      showHomeMsg("Running command...", true);
      const r = await fetch("/smarthome/command?token=" + tok, {{
        method: "POST",
        headers: {{ "Content-Type": "application/json" }},
        body: JSON.stringify({{ text: txt }}),
      }});
      const d = await r.json();
      if (d.ok) {{
        const summary = (d.results || []).map(x => `${{x.device}}: ${{x.detail}}`).join(" · ") || "Done";
        showHomeMsg("Executed — " + summary, true);
      }} else {{
        showHomeMsg(d.error || ((d.results || []).map(x => `${{x.device}}: ${{x.detail}}`).join(" · ")) || "Command failed", false);
      }}
      loadHome();
    }}

    async function saveAndDiscover(prov) {{
      const payload = {{}};
      if (prov === "switchbot") {{
        const t = document.getElementById("sbToken").value.trim();
        const s = document.getElementById("sbSecret").value.trim();
        if (t) payload.switchbot_token = t;
        if (s) payload.switchbot_secret = s;
      }} else if (prov === "tuya") {{
        payload.tuya_region = document.getElementById("tuyaRegion").value;
        const id = document.getElementById("tuyaId").value.trim();
        const s = document.getElementById("tuyaSecret").value.trim();
        const u = document.getElementById("tuyaUid").value.trim();
        if (id) payload.tuya_access_id = id;
        if (s) payload.tuya_access_secret = s;
        if (u) payload.tuya_uid = u;
      }} else if (prov === "kasa") {{
        const e = document.getElementById("kasaEmail").value.trim();
        const pw = document.getElementById("kasaPass").value.trim();
        if (e) payload.kasa_email = e;
        if (pw) payload.kasa_password = pw;
      }}
      showHomeMsg(`Saving & discovering ${{prov}} devices...`, true);
      await fetch("/smarthome/config?token=" + tok, {{
        method: "POST",
        headers: {{ "Content-Type": "application/json" }},
        body: JSON.stringify(payload),
      }});
      const dr = await fetch(`/smarthome/discover/${{prov}}?token=` + tok, {{ method: "POST" }});
      const dd = await dr.json();
      if (!dr.ok) {{
        showHomeMsg(`${{prov}} error: ` + (dd.detail || dr.status), false);
      }} else {{
        showHomeMsg(`Found ${{dd.discovered}} ${{prov}} device(s)!`, true);
      }}
      loadHome();
    }}

    async function addWebhookDevice() {{
      const name = document.getElementById("whName").value.trim();
      const onUrl = document.getElementById("whOnUrl").value.trim();
      if (!name || !onUrl) {{ showHomeMsg("Name and Trigger/On URL are required.", false); return; }}
      const r = await fetch("/smarthome/devices?token=" + tok, {{
        method: "POST",
        headers: {{ "Content-Type": "application/json" }},
        body: JSON.stringify({{
          name,
          aliases: document.getElementById("whAliases").value.trim(),
          provider: "webhook",
          device_type: document.getElementById("whType").value,
          on_url: onUrl,
          off_url: document.getElementById("whOffUrl").value.trim(),
        }}),
      }});
      if (r.ok) {{
        document.getElementById("whName").value = "";
        document.getElementById("whAliases").value = "";
        document.getElementById("whOnUrl").value = "";
        document.getElementById("whOffUrl").value = "";
        showHomeMsg(`Added webhook device "${{name}}"`, true);
        loadHome();
      }} else {{
        showHomeMsg("Failed to add webhook device.", false);
      }}
    }}

    async function devAct(id, action) {{
      const r = await fetch(`/smarthome/devices/${{id}}/action?token=` + tok, {{
        method: "POST",
        headers: {{ "Content-Type": "application/json" }},
        body: JSON.stringify({{ action }}),
      }});
      const d = await r.json();
      showHomeMsg(d.ok ? `${{d.result.device}}: ${{d.result.detail}}` : `Failed: ${{d.result ? d.result.detail : r.status}}`, !!d.ok);
      loadHome();
    }}

    async function delDev(id) {{
      await fetch(`/smarthome/devices/${{id}}?token=` + tok, {{ method: "DELETE" }});
      loadHome();
    }}

    formatStaticTimestamps();
    loadMems();
    setInterval(pollHealth, 2000);
  </script>
</body>
</html>"""
    )
