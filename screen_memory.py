"""Cortex Screen Memory: RapidOCR (PP-OCRv4 ONNX) + optional OFA enrichment.

Extracts sampled keyframes from screen recordings, strips iOS status-bar/keyboard
noise, deduplicates scrolling frames (local Jaccard + optional OFA /v1/cluster),
classifies app/activity categories via OFA /v1/decide, and redacts sensitive PII
via regex + optional OFA /v1/span-ops. Zero cloud APIs required.
"""
from __future__ import annotations

import logging
import os
import re
import subprocess
import tempfile
import threading
from pathlib import Path
from typing import Any

import httpx

log = logging.getLogger("cortex.screen_memory")

OFA_URL = os.environ.get("OFA_URL", "").strip().rstrip("/")
OFA_API_KEY = os.environ.get("OFA_API_KEY", "").strip()

ACTIVITY_OPTIONS = [
    "iPhone Settings",
    "Chat & Messaging",
    "Shopping & Amazon",
    "Web Browsing",
    "Social Media",
    "Email & Inbox",
    "Finance & Banking",
    "Video & Media",
    "Notes & Productivity",
    "Smart Home",
    "Coding & Terminal",
]

_ocr_engine = None
_ocr_lock = threading.Lock()

_CARD_RE = re.compile(r"\b(?:\d[ -]*?){13,19}\b")
_OTP_RE = re.compile(r"(?i)\b(code|otp|pin|passcode|verification)\s*[:#=-]?\s*(\d{4,8})\b")
_CLOCK_RE = re.compile(r"^\d{1,2}:\d{2}(?:\s*[ap]m)?$", re.IGNORECASE)
_PCT_RE = re.compile(r"^\d{1,3}%$")
_NOISE_EXACT = {
    "123", "abc", "space", "return", "done", "go", "search", "send",
    "5g", "5g+", "lte", "4g", "3g", "wifi", "wi-fi", "sos",
    "qwertyuiop", "asdfghjkl", "zxcvbnm",
}


def get_ocr_engine():
    global _ocr_engine
    if _ocr_engine is not None:
        return _ocr_engine
    with _ocr_lock:
        if _ocr_engine is None:
            from rapidocr_onnxruntime import RapidOCR
            log.info("Loading RapidOCR (PP-OCRv4 ONNX) engine...")
            _ocr_engine = RapidOCR()
            log.info("Loaded RapidOCR engine")
    return _ocr_engine


def _format_mmss(sec: float) -> str:
    s = max(0, int(round(sec)))
    return f"{s // 60:02d}:{s % 60:02d}"


def _extract_keyframes(
    video_path: Path,
    duration_sec: float,
    tmp_dir: Path,
    max_frames: int = 12,
) -> list[tuple[float, Path]]:
    dur = max(1.0, float(duration_sec or 1.0))
    step = max(8.0, dur / max(1, max_frames))
    if dur < 20.0:
        step = max(3.0, dur / 3.0)
    pattern = str(tmp_dir / "f_%03d.jpg")
    res = subprocess.run(
        [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-i", str(video_path),
            "-vf", f"fps=1/{step:.2f},scale=720:-2",
            "-q:v", "3",
            pattern,
        ],
        capture_output=True,
        text=True,
        timeout=90,
    )
    if res.returncode != 0:
        log.warning("Keyframe extraction failed for %s: %s", video_path.name, (res.stderr or "")[:200])
        return []
    frames = sorted(tmp_dir.glob("f_*.jpg"))[:max_frames]
    return [(i * step, fp) for i, fp in enumerate(frames)]


def _is_keyboard_or_chrome_noise(line: str) -> bool:
    s = line.strip()
    if not s:
        return True
    if _CLOCK_RE.match(s) or _PCT_RE.match(s):
        return True
    low = s.lower()
    if low in _NOISE_EXACT:
        return True
    compact = re.sub(r"\s+", "", low)
    if len(compact) <= 1:
        return True
    if compact in {"qwertyuiop", "asdfghjkl", "zxcvbnm", "1234567890"}:
        return True
    # Space-separated QWERTY rows (e.g. "q w e r t y u i o p")
    tokens = low.split()
    if len(tokens) >= 5 and all(len(t) == 1 and t.isalpha() for t in tokens):
        return True
    return False


def _clean_ocr_lines(raw_lines: list[tuple[str, float]]) -> str:
    cleaned: list[str] = []
    prev_low = ""
    for text, conf in raw_lines:
        if conf < 0.55:
            continue
        norm = re.sub(r"\s+", " ", (text or "").strip())
        if _is_keyboard_or_chrome_noise(norm):
            continue
        low = norm.lower()
        if low == prev_low:
            continue
        cleaned.append(norm)
        prev_low = low
    return " · ".join(cleaned).strip()


def ocr_image_sync(img_path: Path) -> str:
    if not img_path.exists() or img_path.stat().st_size < 256:
        return ""
    try:
        engine = get_ocr_engine()
        with _ocr_lock:
            result, _elapse = engine(str(img_path))
        if not result:
            return ""
        raw_lines: list[tuple[str, float]] = []
        for item in result:
            if not item or len(item) < 3:
                continue
            txt = str(item[1] or "")
            try:
                conf = float(item[2])
            except Exception:
                conf = 0.0
            raw_lines.append((txt, conf))
        text = _clean_ocr_lines(raw_lines)
        return text if len(text) >= 18 else ""
    except Exception as e:
        log.warning("RapidOCR failed for %s: %s", img_path.name, e)
        return ""


def _word_set(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]{2,}", text.lower()))


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    union = len(a | b)
    return inter / union if union else 0.0


def _ofa_post(path: str, payload: dict[str, Any]) -> dict[str, Any] | None:
    if not OFA_URL:
        return None
    headers = {"Content-Type": "application/json"}
    if OFA_API_KEY:
        headers["Authorization"] = f"Bearer {OFA_API_KEY}"
    try:
        with httpx.Client(timeout=15.0) as client:
            r = client.post(f"{OFA_URL}{path}", headers=headers, json=payload)
        if r.status_code != 200:
            log.warning("OFA %s HTTP %d: %s", path, r.status_code, r.text[:160])
            return None
        return r.json()
    except Exception as e:
        log.warning("OFA %s request failed: %s", path, e)
        return None


def _cluster_frames_ofa(items: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], bool]:
    if not items:
        return [], False
    # Fast local pass: collapse adjacent near-duplicates (e.g. idle or tiny scroll)
    deduped: list[dict[str, Any]] = []
    for it in items:
        ws = _word_set(it["text"])
        if deduped and _jaccard(_word_set(deduped[-1]["text"]), ws) >= 0.72:
            if len(it["text"]) > len(deduped[-1]["text"]):
                deduped[-1] = it
            continue
        deduped.append(it)

    if not OFA_URL or len(deduped) < 2:
        return deduped, False

    res = _ofa_post(
        "/v1/cluster",
        {
            "items": [d["text"][:1000] for d in deduped],
            "threshold": 0.65,
        },
    )
    if not res or not isinstance(res.get("clusters"), list):
        return deduped, False

    keep_indices: list[int] = []
    for cl in res["clusters"]:
        members = [int(i) for i in (cl.get("members") or []) if 0 <= int(i) < len(deduped)]
        if not members:
            continue
        best_idx = max(members, key=lambda idx: len(deduped[idx]["text"]))
        keep_indices.append(best_idx)
    keep_indices = sorted(set(keep_indices))
    return ([deduped[i] for i in keep_indices] or deduped), True


def _heuristic_activity(text: str) -> str:
    low = text.lower()
    if any(k in low for k in ("settings", "vpn", "device management", "auto-lock", "display & brightness", "battery", "wi-fi")):
        return "iPhone Settings"
    if any(k in low for k in ("amazon", "add to cart", "buy now", "prime", "checkout", "delivery")):
        return "Shopping & Amazon"
    if any(k in low for k in ("youtube", "watch", "playlist", "subscribe", "netflix")):
        return "Video & Media"
    if any(k in low for k in ("inbox", "gmail", "compose", "reply", "subject")):
        return "Email & Inbox"
    if any(k in low for k in ("terminal", "github", "python", "docker", "commit", "ssh")):
        return "Coding & Terminal"
    if any(k in low for k in ("bank", "balance", "transfer", "credit card", "statement")):
        return "Finance & Banking"
    if any(k in low for k in ("cortex", "switchbot", "kasa", "tuya", "smart home")):
        return "Smart Home"
    return "Web Browsing"


def _classify_activity(text: str) -> tuple[str, bool]:
    res = _ofa_post(
        "/v1/decide",
        {
            "state": text[:1500],
            "question": "Which app or activity is shown on this phone screen?",
            "kind": "choice",
            "options": ACTIVITY_OPTIONS,
        },
    )
    if res and res.get("answer"):
        return str(res["answer"]), True
    return _heuristic_activity(text), False


def _sanitize_text(text: str) -> tuple[str, bool]:
    if not text:
        return "", False
    # Always mask card-like numbers and OTPs locally first
    sanitized = _CARD_RE.sub(lambda m: "[REDACTED]" if sum(c.isdigit() for c in m.group(0)) >= 13 else m.group(0), text)
    sanitized = _OTP_RE.sub(lambda m: f"{m.group(1)}: [REDACTED]", sanitized)
    if not OFA_URL:
        return sanitized, False

    chunk_limit = 3000
    if len(sanitized) <= chunk_limit:
        res = _ofa_post(
            "/v1/span-ops",
            {
                "text": sanitized,
                "allowed_ops": ["REDACT_PII", "DELETE_BOILERPLATE"],
                "apply_patch": True,
            },
        )
        if res and isinstance(res.get("sanitized_text"), str) and res["sanitized_text"].strip():
            return res["sanitized_text"].strip(), True
        return sanitized, False

    out_parts: list[str] = []
    used_ofa = False
    for line in sanitized.splitlines():
        if not line.strip():
            continue
        res = _ofa_post(
            "/v1/span-ops",
            {
                "text": line[:chunk_limit],
                "allowed_ops": ["REDACT_PII", "DELETE_BOILERPLATE"],
                "apply_patch": True,
            },
        )
        if res and isinstance(res.get("sanitized_text"), str) and res["sanitized_text"].strip():
            out_parts.append(res["sanitized_text"].strip())
            used_ofa = True
        else:
            out_parts.append(line)
    return "\n".join(out_parts), used_ofa


def analyze_screen_video_sync(video_path: Path, duration_sec: float) -> dict[str, Any]:
    empty = {
        "activities": [],
        "summary": "",
        "frames_analyzed": 0,
        "unique_screens": 0,
        "ofa_used": False,
    }
    if not video_path.exists() or video_path.stat().st_size < 1024:
        return empty

    with tempfile.TemporaryDirectory(prefix="cortex_ocr_") as td:
        frames = _extract_keyframes(video_path, duration_sec, Path(td))
        if not frames:
            return empty
        items: list[dict[str, Any]] = []
        for ts, fp in frames:
            txt = ocr_image_sync(fp)
            if txt:
                items.append({"ts": ts, "text": txt})
        if not items:
            return {**empty, "frames_analyzed": len(frames)}

        unique, used_cluster = _cluster_frames_ofa(items)
        ofa_used = used_cluster
        activities: list[str] = []
        seen_acts: set[str] = set()
        bullets: list[str] = []
        total_len = 0

        for it in unique:
            act, u_dec = _classify_activity(it["text"])
            ofa_used = ofa_used or u_dec
            if act not in seen_acts:
                seen_acts.add(act)
                activities.append(act)
            snippet = it["text"][:280].strip()
            line = f"• [{_format_mmss(it['ts'])} · {act}] {snippet}"
            if total_len + len(line) > 2500:
                break
            bullets.append(line)
            total_len += len(line) + 1

        raw_summary = "\n".join(bullets)
        clean_summary, u_san = _sanitize_text(raw_summary)
        ofa_used = ofa_used or u_san
        return {
            "activities": activities,
            "summary": clean_summary,
            "frames_analyzed": len(frames),
            "unique_screens": len(unique),
            "ofa_used": ofa_used,
        }
