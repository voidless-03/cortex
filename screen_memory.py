"""Cortex Screen Memory: Tesseract 5 (English) + OFA PII redaction + free summary.

Extracts cropped keyframes from screen recordings (stripping status bar & home
bar), auto-inverts dark-mode screens for crisp English OCR via Tesseract 5,
deduplicates repeated/idle frames, scrubs sensitive PII locally (regex + optional
OFA /v1/span-ops), and turns unique screens into a clean plain-English summary
via optional free OpenRouter models (fallback: structured timestamped blocks).
"""
from __future__ import annotations

import json
import logging
import os
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import httpx
from PIL import Image, ImageOps, ImageStat

log = logging.getLogger("cortex.screen_memory")

OFA_URL = os.environ.get("OFA_URL", "").strip().rstrip("/")
OFA_API_KEY = os.environ.get("OFA_API_KEY", "").strip()
OPENROUTER_API_KEY = os.environ.get("OPENROUTER_API_KEY", "").strip()
OPENROUTER_MODEL = (
    os.environ.get("OPENROUTER_MODEL", "nvidia/nemotron-3.5-lightning:free").strip()
    or "nvidia/nemotron-3.5-lightning:free"
)

ACTIVITY_OPTIONS = [
    "iPhone Settings",
    "Shortcuts & Automation",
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

_CARD_RE = re.compile(r"\b(?:\d[ -]*?){13,19}\b")
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_OTP_RE = re.compile(r"(?i)\b(code|otp|pin|passcode|verification)\s*[:#=-]?\s*(\d{4,8})\b")
_CLOCK_RE = re.compile(r"^\d{1,2}:\d{2}(?:\s*[ap]m)?$", re.IGNORECASE)
_PCT_RE = re.compile(r"^\d{1,3}%$")
_BARE_NUM_RE = re.compile(r"^\d{1,2}$")
_NOISE_EXACT = {
    "123", "abc", "space", "return", "done", "go", "search", "send",
    "5g", "5g+", "lte", "4g", "3g", "wifi", "wi-fi", "sos",
    "qwertyuiop", "asdfghjkl", "zxcvbnm",
}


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
    # Crop out top status bar (6%) and bottom home indicator (4%), keep up to 1080px wide
    vf = f"crop=iw:ih*0.90:0:ih*0.06,fps=1/{step:.2f},scale='min(1080,iw)':-2"
    res = subprocess.run(
        [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-i", str(video_path),
            "-vf", vf,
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


def _is_noise_line(line: str) -> bool:
    s = line.strip()
    if not s:
        return True
    if _CLOCK_RE.match(s) or _PCT_RE.match(s) or _BARE_NUM_RE.match(s):
        return True
    low = s.lower()
    if low in _NOISE_EXACT:
        return True
    compact = re.sub(r"\s+", "", low)
    if len(compact) <= 1:
        return True
    if compact in {"qwertyuiop", "asdfghjkl", "zxcvbnm", "1234567890"}:
        return True
    tokens = low.split()
    if len(tokens) >= 5 and all(len(t) == 1 and t.isalpha() for t in tokens):
        return True
    # Drop pure symbol/punctuation junk lines
    if sum(c.isalnum() for c in s) < 2:
        return True
    return False


def _clean_ocr_text(raw: str) -> str:
    cleaned: list[str] = []
    prev_low = ""
    for line in raw.splitlines():
        norm = re.sub(r"[ \t]+", " ", line).strip()
        if _is_noise_line(norm):
            continue
        low = norm.lower()
        if low == prev_low:
            continue
        cleaned.append(norm)
        prev_low = low
    return "\n".join(cleaned).strip()


def _truncate_clean(text: str, limit: int = 280) -> str:
    s = re.sub(r"\s+", " ", text).strip()
    if len(s) <= limit:
        return s
    cut = s[:limit]
    if " " in cut:
        cut = cut.rsplit(" ", 1)[0]
    cut = cut.rstrip(".,;:- ")
    return f"{cut}…"


def ocr_image_sync(img_path: Path) -> str:
    if not img_path.exists() or img_path.stat().st_size < 256:
        return ""
    tmp_png: Path | None = None
    try:
        with Image.open(img_path) as im:
            gray = im.convert("L")
            mean_val = ImageStat.Stat(gray).mean[0]
            # Auto-invert dark-mode screenshots so Tesseract sees dark text on light background
            if mean_val < 128.0:
                gray = ImageOps.invert(gray)
            gray = ImageOps.autocontrast(gray, cutoff=1)
            with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tf:
                tmp_png = Path(tf.name)
            gray.save(tmp_png, format="PNG")

        res = subprocess.run(
            ["tesseract", str(tmp_png), "stdout", "--oem", "1", "--psm", "6", "-l", "eng"],
            capture_output=True,
            text=True,
            timeout=25,
        )
        if res.returncode != 0:
            log.warning("Tesseract failed for %s: %s", img_path.name, (res.stderr or "")[:160])
            return ""
        text = _clean_ocr_text(res.stdout or "")
        return text if len(text) >= 20 else ""
    except Exception as e:
        log.warning("Tesseract OCR error for %s: %s", img_path.name, e)
        return ""
    finally:
        if tmp_png is not None:
            tmp_png.unlink(missing_ok=True)


def _word_set(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]{2,}", text.lower()))


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    union = len(a | b)
    return inter / union if union else 0.0


def _dedupe_frames(items: list[dict[str, Any]], max_unique: int = 10) -> list[dict[str, Any]]:
    kept: list[dict[str, Any]] = []
    kept_words: list[set[str]] = []
    for it in items:
        ws = _word_set(it["text"])
        if len(ws) < 3:
            continue
        # Compare against the previous frame first (replace if richer)
        if kept and _jaccard(kept_words[-1], ws) >= 0.62:
            if len(it["text"]) > len(kept[-1]["text"]):
                kept[-1] = it
                kept_words[-1] = ws
            continue
        # Skip frames that closely repeat an earlier unique screen
        if any(_jaccard(prev_ws, ws) >= 0.62 for prev_ws in kept_words):
            continue
        kept.append(it)
        kept_words.append(ws)
        if len(kept) >= max_unique:
            break
    return kept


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


def _heuristic_activity(text: str) -> str:
    low = text.lower()
    if any(k in low for k in ("automation", "shortcuts", "airplane mode", "when this device")):
        return "Shortcuts & Automation"
    if any(k in low for k in ("settings", "vpn", "device management", "auto-lock", "display & brightness", "battery")):
        return "iPhone Settings"
    if any(k in low for k in ("amazon", "add to cart", "buy now", "prime", "checkout", "delivery")):
        return "Shopping & Amazon"
    if any(k in low for k in ("youtube", "watch", "playlist", "subscribe", "netflix")):
        return "Video & Media"
    if any(k in low for k in ("inbox", "gmail", "compose", "subject")):
        return "Email & Inbox"
    if any(k in low for k in ("terminal", "github", "python", "docker", "commit", "ssh", "exit code")):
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


def _looks_like_real_pii(snippet: str) -> bool:
    if len(snippet) < 5:
        return False
    if "@" in snippet and "." in snippet:
        return True
    if sum(c.isdigit() for c in snippet) >= 7:
        return True
    return False


def _apply_safe_span_ops(text: str, ops: list[dict[str, Any]]) -> str:
    n = len(text)
    valid: list[tuple[int, int]] = []
    for op in ops:
        if op.get("op") != "REDACT_PII":
            continue
        if float(op.get("p", 0.0) or 0.0) < 0.80:
            continue
        try:
            start = int(op["start"])
            end = int(op["end"])
        except Exception:
            continue
        if not (0 <= start < end <= n):
            continue
        if start > 0 and text[start - 1].isalnum():
            continue
        if end < n and text[end].isalnum():
            continue
        if not _looks_like_real_pii(text[start:end]):
            continue
        valid.append((start, end))

    if not valid:
        return text

    valid.sort(key=lambda pair: (pair[0], pair[1]), reverse=True)
    out = text
    last_start = n + 1
    for start, end in valid:
        if end > last_start:
            continue
        out = out[:start] + "[REDACTED]" + out[end:]
        last_start = start
    return out


def _sanitize_text(text: str) -> tuple[str, bool]:
    if not text:
        return "", False
    sanitized = _CARD_RE.sub(
        lambda m: "[REDACTED]" if sum(c.isdigit() for c in m.group(0)) >= 13 else m.group(0),
        text,
    )
    sanitized = _EMAIL_RE.sub("[REDACTED]", sanitized)
    sanitized = _OTP_RE.sub(lambda m: f"{m.group(1)}: [REDACTED]", sanitized)
    if not OFA_URL:
        return sanitized, False

    chunk_limit = 3000
    if len(sanitized) <= chunk_limit:
        res = _ofa_post(
            "/v1/span-ops",
            {
                "text": sanitized,
                "allowed_ops": ["REDACT_PII"],
                "threshold": 0.80,
                "apply_patch": False,
            },
        )
        if res and isinstance(res.get("ops"), list):
            return _apply_safe_span_ops(sanitized, res["ops"]), True
        return sanitized, False

    out_parts: list[str] = []
    used_ofa = False
    for line in sanitized.splitlines():
        if not line.strip():
            out_parts.append(line)
            continue
        res = _ofa_post(
            "/v1/span-ops",
            {
                "text": line[:chunk_limit],
                "allowed_ops": ["REDACT_PII"],
                "threshold": 0.80,
                "apply_patch": False,
            },
        )
        if res and isinstance(res.get("ops"), list):
            out_parts.append(_apply_safe_span_ops(line, res["ops"]))
            used_ofa = True
        else:
            out_parts.append(line)
    return "\n".join(out_parts), used_ofa


def _parse_summary_json(raw: str) -> dict[str, Any] | None:
    s = (raw or "").strip()
    if not s:
        return None
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*", "", s)
        s = re.sub(r"\s*```$", "", s)
    m = re.search(r"\{[\s\S]*\}", s)
    if not m:
        return None
    try:
        data = json.loads(m.group(0))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def _summarize_with_openrouter(
    screens: list[dict[str, Any]],
    transcript: str = "",
) -> tuple[list[str], str, bool]:
    if not OPENROUTER_API_KEY or not screens:
        return [], "", False

    parts: list[str] = []
    total = 0
    for sc in screens:
        block = f"[{_format_mmss(sc['ts'])}]\n{sc['text'][:550]}"
        if total + len(block) > 6000:
            break
        parts.append(block)
        total += len(block) + 2
    if transcript:
        parts.append(f"[Spoken audio]\n{transcript[:1000]}")
    user_content = "\n\n".join(parts)

    system_prompt = (
        "You summarize what a user did on their phone during a screen recording segment from OCR text "
        "(and optional speech). Ignore UI chrome, keyboard suggestions, battery/time, and garbled OCR artifacts. "
        "Be concrete and specific about apps, topics, pages, and actions. Never invent facts not in the text.\n"
        "Return ONLY valid JSON with no markdown fences:\n"
        '{"apps": ["App1", "App2"], "headline": "One crisp plain-English sentence summarizing what happened.", '
        '"bullets": ["Concrete action or topic 1.", "Concrete action or topic 2."]}\n'
        "Keep 2 to 5 short, clear bullets."
    )

    models_to_try = [OPENROUTER_MODEL]
    if OPENROUTER_MODEL != "openrouter/free":
        models_to_try.append("openrouter/free")

    for model in models_to_try:
        try:
            payload: dict[str, Any] = {
                "model": model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_content},
                ],
                "temperature": 0.1,
                "max_tokens": 500,
                "reasoning": {"enabled": False},
            }
            with httpx.Client(timeout=35.0) as client:
                r = client.post(
                    "https://openrouter.ai/api/v1/chat/completions",
                    headers={
                        "Authorization": f"Bearer {OPENROUTER_API_KEY}",
                        "Content-Type": "application/json",
                    },
                    json=payload,
                )
            if r.status_code != 200:
                log.warning("OpenRouter (%s) HTTP %d: %s", model, r.status_code, r.text[:160])
                continue
            body = r.json()
            content = ((body.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
            parsed = _parse_summary_json(content)
            if not parsed:
                log.warning("OpenRouter (%s) returned non-JSON summary: %r", model, content[:160])
                continue
            apps = [str(a).strip() for a in (parsed.get("apps") or []) if str(a).strip()][:5]
            headline = str(parsed.get("headline") or "").strip()
            bullets = [str(b).strip().lstrip("•-* ").strip() for b in (parsed.get("bullets") or []) if str(b).strip()][:5]
            if not headline and not bullets:
                continue
            lines: list[str] = []
            if headline:
                lines.append(headline)
            if bullets:
                if lines:
                    lines.append("")
                lines.extend(f"• {b}" for b in bullets)
            return apps, "\n".join(lines).strip(), True
        except Exception as e:
            log.warning("OpenRouter (%s) summary failed: %s", model, e)

    return [], "", False


def analyze_screen_video_sync(
    video_path: Path,
    duration_sec: float,
    transcript: str = "",
) -> dict[str, Any]:
    empty = {
        "activities": [],
        "summary": "",
        "frames_analyzed": 0,
        "unique_screens": 0,
        "ofa_used": False,
        "summarizer_used": False,
    }
    if not video_path.exists() or video_path.stat().st_size < 1024:
        return empty

    with tempfile.TemporaryDirectory(prefix="cortex_ocr_") as td:
        frames = _extract_keyframes(video_path, duration_sec, Path(td))
        if not frames:
            return empty
        raw_items: list[dict[str, Any]] = []
        for ts, fp in frames:
            txt = ocr_image_sync(fp)
            if txt:
                raw_items.append({"ts": ts, "text": txt})
        if not raw_items:
            return {**empty, "frames_analyzed": len(frames)}

        unique = _dedupe_frames(raw_items, max_unique=10)
        ofa_used = False
        sanitized_screens: list[dict[str, Any]] = []
        for it in unique:
            clean_txt, u_san = _sanitize_text(it["text"])
            ofa_used = ofa_used or u_san
            if clean_txt:
                sanitized_screens.append({"ts": it["ts"], "text": clean_txt})

        if not sanitized_screens:
            return {**empty, "frames_analyzed": len(frames)}

        clean_tx, u_tx = _sanitize_text(transcript) if transcript else ("", False)
        ofa_used = ofa_used or u_tx

        apps, llm_summary, used_llm = _summarize_with_openrouter(sanitized_screens, clean_tx)
        if used_llm and llm_summary:
            return {
                "activities": apps or ["Screen"],
                "summary": llm_summary,
                "frames_analyzed": len(frames),
                "unique_screens": len(sanitized_screens),
                "ofa_used": ofa_used,
                "summarizer_used": True,
            }

        # Fallback: structured timestamped blocks (no dot soup, PII already redacted)
        activities: list[str] = []
        seen_acts: set[str] = set()
        blocks: list[str] = []
        total_len = 0
        for sc in sanitized_screens:
            act, u_dec = _classify_activity(sc["text"])
            ofa_used = ofa_used or u_dec
            if act not in seen_acts:
                seen_acts.add(act)
                activities.append(act)
            block = f"[{_format_mmss(sc['ts'])} | {act}]\n{_truncate_clean(sc['text'], 280)}"
            if total_len + len(block) > 2600:
                break
            blocks.append(block)
            total_len += len(block) + 2

        return {
            "activities": activities,
            "summary": "\n\n".join(blocks),
            "frames_analyzed": len(frames),
            "unique_screens": len(sanitized_screens),
            "ofa_used": ofa_used,
            "summarizer_used": False,
        }
