"""Cortex Smart Home: wake-word command parser + SwitchBot, Tuya/Lloyd's, Kasa, and Webhook drivers."""
from __future__ import annotations

import asyncio
import base64
import hashlib
import hmac
import json
import logging
import re
import time
import uuid
from typing import Any, Callable

import httpx

log = logging.getLogger("cortex.smarthome")

TUYA_ENDPOINTS = {
    "us": "https://openapi.tuyaus.com",
    "eu": "https://openapi.tuyaeu.com",
    "in": "https://openapi.tuyain.com",
    "cn": "https://openapi.tuyacn.com",
}

SECRET_KEYS = {
    "switchbot_token",
    "switchbot_secret",
    "tuya_access_id",
    "tuya_access_secret",
    "kasa_password",
}

CONFIG_KEYS = {
    "wake_word",
    "switchbot_token",
    "switchbot_secret",
    "tuya_region",
    "tuya_access_id",
    "tuya_access_secret",
    "tuya_uid",
    "kasa_email",
    "kasa_password",
}


def init_smarthome_db(conn) -> None:
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS smarthome_config (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS smarthome_devices (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now')),
            name TEXT NOT NULL,
            aliases TEXT DEFAULT '',
            provider TEXT NOT NULL,
            external_id TEXT NOT NULL,
            device_type TEXT DEFAULT 'switch',
            meta_json TEXT DEFAULT '{}',
            UNIQUE(provider, external_id)
        );
        CREATE TABLE IF NOT EXISTS smarthome_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now')),
            transcript TEXT DEFAULT '',
            command TEXT DEFAULT '',
            device_name TEXT DEFAULT '',
            action TEXT DEFAULT '',
            ok INTEGER DEFAULT 0,
            detail TEXT DEFAULT ''
        );
        """
    )
    conn.execute(
        "INSERT OR IGNORE INTO smarthome_config(key, value) VALUES ('wake_word', 'cortex')"
    )
    conn.execute(
        "INSERT OR IGNORE INTO smarthome_config(key, value) VALUES ('tuya_region', 'us')"
    )


def get_config(db_fn: Callable) -> dict[str, str]:
    with db_fn() as conn:
        rows = conn.execute("SELECT key, value FROM smarthome_config").fetchall()
    cfg = {r["key"]: r["value"] for r in rows}
    cfg.setdefault("wake_word", "cortex")
    cfg.setdefault("tuya_region", "us")
    return cfg


def update_config(db_fn: Callable, updates: dict[str, Any]) -> dict[str, str]:
    with db_fn() as conn:
        for k, v in updates.items():
            if k not in CONFIG_KEYS or v is None:
                continue
            val = str(v).strip()
            if k == "wake_word":
                if not val:
                    continue
                val = val.lower()
            elif k == "tuya_region":
                val = val.lower() if val.lower() in TUYA_ENDPOINTS else "us"
            elif not val:
                continue
            conn.execute(
                "INSERT INTO smarthome_config(key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                (k, val),
            )
    return get_config(db_fn)


def get_public_state(db_fn: Callable) -> dict[str, Any]:
    cfg = get_config(db_fn)
    with db_fn() as conn:
        devs = [
            dict(r)
            for r in conn.execute(
                "SELECT id, created_at, name, aliases, provider, external_id, device_type, meta_json FROM smarthome_devices ORDER BY id DESC"
            ).fetchall()
        ]
        logs = [
            dict(r)
            for r in conn.execute(
                "SELECT id, created_at, transcript, command, device_name, action, ok, detail FROM smarthome_logs ORDER BY id DESC LIMIT 30"
            ).fetchall()
        ]
    return {
        "wake_word": cfg.get("wake_word", "cortex"),
        "providers": {
            "switchbot": {
                "configured": bool(cfg.get("switchbot_token") and cfg.get("switchbot_secret")),
            },
            "tuya": {
                "configured": bool(cfg.get("tuya_access_id") and cfg.get("tuya_access_secret") and cfg.get("tuya_uid")),
                "region": cfg.get("tuya_region", "us"),
                "uid": cfg.get("tuya_uid", ""),
            },
            "kasa": {
                "configured": bool(cfg.get("kasa_email") and cfg.get("kasa_password")),
                "email": cfg.get("kasa_email", ""),
            },
        },
        "devices": devs,
        "logs": logs,
    }


# ---------------------------------------------------------------------------
# Wake-word & natural command parser
# ---------------------------------------------------------------------------
_ACTION_VERBS = r"(?:turn|switch|power|shut|open|close|raise|lower|set|dim|brighten|press|push|hit|stop|pause|run|trigger|activate|start)"
_CORTEX_PHONETIC = r"(?:cortez|cortes|kortex|courtex|quartex|core\s*tech|cor\s*tech|core\s*text|cor\s*text|core\s*tax)"
_FILLER = {"the", "my", "please", "to", "percent", "at", "up", "down", "all", "everything"}
_PRONOUN_TARGETS = {"it", "them", "that", "this", "back", "it back", "that back", "them back", ""}
_TRAILING_FILLER_RE = re.compile(
    r"(?:[\s,]+(?:actually|please|thanks|thank\s+you|right\s+now|now|for\s+me|instead|again|too|as\s+well|never\s*mind|nevermind))+[\s,.:;!?]*$",
    flags=re.IGNORECASE,
)
_PENDING_WAKE_TS: float = 0.0
_LAST_CMD_TS: float = 0.0
_LAST_DEVICES: list[dict[str, Any]] = []


def get_whisper_prompt(db_fn: Callable) -> str:
    """Natural-sentence vocabulary hint for FAST Whisper (wake word + device names/aliases)."""
    cfg = get_config(db_fn)
    wake = (cfg.get("wake_word") or "cortex").strip()
    wake_cap = wake.capitalize() if wake.islower() else wake
    seen: set[str] = {wake_cap.lower()}
    dev_names: list[str] = []

    def _add(term: str) -> None:
        t = term.strip()
        if not t:
            return
        key = t.lower()
        if key not in seen:
            seen.add(key)
            dev_names.append(t)

    with db_fn() as conn:
        rows = conn.execute(
            "SELECT name, aliases FROM smarthome_devices ORDER BY id ASC"
        ).fetchall()
    for r in rows:
        _add(r["name"] or "")
        for alias in (r["aliases"] or "").split(","):
            _add(alias)

    if dev_names:
        prompt = f"{wake_cap}, turn on or turn off {', '.join(dev_names)}"
        if len(prompt) > 220:
            prompt = prompt[:220].rsplit(",", 1)[0].strip()
        return f"{prompt}."
    return f"{wake_cap}, turn on or turn off."


def _normalize_cmd_verbs(s: str) -> str:
    return re.sub(r"\b(turn|switch|power|shut)(on|off)\b", r"\1 \2", s, flags=re.IGNORECASE)


def _clean_target(raw: str) -> str:
    tokens = re.findall(r"[a-z0-9]+", raw.lower())
    return " ".join(t for t in tokens if t not in {"the", "my", "please", "percent", "a", "an", "back"}).strip()


def _parse_single_clause(cmd: str) -> dict[str, Any]:
    clean_cmd = _TRAILING_FILLER_RE.sub("", cmd).strip() or cmd
    low = clean_cmd.lower()
    action = ""
    value: int | None = None
    target = ""

    # Percentage / level commands (e.g. "set living room blinds to 50%", "dim bedroom lights to 30")
    m_lvl = re.search(r"^(?:set|dim|brighten|raise|lower|open|close)\s+(?:the\s+|my\s+)?(.+?)\s+(?:to\s+)?(\d{1,3})\s*(?:%|percent)?$", low)
    m_mid = re.search(r"^(?:turn|switch|power|shut)\s+(?:the\s+|my\s+)?(.+?)\s+(?:back\s+)?(on|off)$", low)
    if m_lvl:
        action = "set_level"
        target = _clean_target(m_lvl.group(1))
        value = max(0, min(100, int(m_lvl.group(2))))
    elif re.search(r"^(?:turn|switch|power)\s+on\b", low):
        action = "on"
        target = _clean_target(re.sub(r"^(?:turn|switch|power)\s+on\s*", "", low))
    elif re.search(r"^(?:turn|switch|power|shut)\s+off\b", low):
        action = "off"
        target = _clean_target(re.sub(r"^(?:turn|switch|power|shut)\s+off\s*", "", low))
    elif m_mid:
        action = m_mid.group(2)
        target = _clean_target(m_mid.group(1))
    elif re.search(r"^(.+?)\s+(?:turn|switch)?\s*(?:back\s+)?on$", low):
        action = "on"
        target = _clean_target(re.sub(r"\s+(?:turn|switch)?\s*(?:back\s+)?on$", "", low))
    elif re.search(r"^(.+?)\s+(?:turn|switch|shut)?\s*(?:back\s+)?off$", low):
        action = "off"
        target = _clean_target(re.sub(r"\s+(?:turn|switch|shut)?\s*(?:back\s+)?off$", "", low))
    elif re.search(r"^(?:open|raise)\b", low):
        action = "open"
        target = _clean_target(re.sub(r"^(?:open|raise)\s*", "", low))
    elif re.search(r"^(?:close|lower|shut)\b", low):
        action = "close"
        target = _clean_target(re.sub(r"^(?:close|lower|shut)\s*", "", low))
    elif re.search(r"^(?:stop|pause)\b", low):
        action = "stop"
        target = _clean_target(re.sub(r"^(?:stop|pause)\s*", "", low))
    elif re.search(r"^(?:press|push|hit|trigger|run|activate|start)\b", low):
        action = "press"
        target = _clean_target(re.sub(r"^(?:press|push|hit|trigger|run|activate|start)\s*", "", low))
    elif re.search(r"^on\s+.+", low):
        action = "on"
        target = _clean_target(re.sub(r"^on\s+", "", low))
    elif re.search(r"^off\s+.+", low):
        action = "off"
        target = _clean_target(re.sub(r"^off\s+", "", low))
    else:
        return {"command": cmd, "action": "unknown", "value": None, "target": _clean_target(low)}

    return {"command": cmd, "action": action, "value": value, "target": target}


def parse_wake_commands(
    text: str,
    wake_word: str = "cortex",
    allow_bare_command: bool = False,
) -> list[dict[str, Any]] | None:
    if not text or not wake_word:
        return None
    w = wake_word.strip().lower()
    stripped = _normalize_cmd_verbs(text.strip())

    # Bare wake-word only (e.g. "Cortex." / "Hey Cortex") -> listen for next utterance
    wake_re = re.escape(w)
    if w == "cortex":
        wake_re = rf"(?:cortex|{_CORTEX_PHONETIC})"
    if re.match(rf"^(?:hey\s+|ok\s+|okay\s+)?{wake_re}[\s,.:;!?]*$", stripped, flags=re.IGNORECASE):
        return [{"command": "", "action": "wake_only", "value": None, "target": ""}]

    m = re.search(rf"\b(?:hey\s+|ok\s+|okay\s+)?{re.escape(w)}[\s,.:;!?-]+(.+)$", stripped, flags=re.IGNORECASE)
    if not m and w == "cortex":
        m = re.search(
            rf"\b(?:hey\s+|ok\s+|okay\s+)?{_CORTEX_PHONETIC}[\s,.:;!?-]+({_ACTION_VERBS}\b.+)$",
            stripped,
            flags=re.IGNORECASE,
        )
    if m:
        cmd = m.group(1).strip().rstrip(".!?")
    elif allow_bare_command:
        bare = re.sub(
            r"^(?:actually|never\s*mind|nevermind|wait|no|now|ok|okay|also|and|please)[\s,]+",
            "",
            stripped,
            flags=re.IGNORECASE,
        ).strip()
        if re.match(rf"^{_ACTION_VERBS}\b", bare, flags=re.IGNORECASE):
            cmd = bare.rstrip(".!?")
        else:
            return None
    else:
        return None

    parts = re.split(
        rf"\s*(?:,?\s+(?:and\s+then|and|then)\s+|;\s*|,\s+)(?={_ACTION_VERBS}\b)",
        cmd,
        flags=re.IGNORECASE,
    )
    clauses: list[dict[str, Any]] = []
    for p in parts:
        c = p.strip().rstrip(".!?").strip()
        if c:
            clauses.append(_parse_single_clause(c))
    return clauses or None


def parse_wake_command(
    text: str,
    wake_word: str = "cortex",
    allow_bare_command: bool = False,
) -> dict[str, Any] | None:
    parsed = parse_wake_commands(text, wake_word=wake_word, allow_bare_command=allow_bare_command)
    return parsed[0] if parsed else None


def _match_devices_single(devices: list[dict[str, Any]], t: str) -> tuple[int, list[dict[str, Any]]]:
    if not t or not devices:
        return 0, []

    # Group aliases
    group_map = {
        ("all lights", "lights", "all bulbs", "bulbs"): {"light", "bulb"},
        ("all plugs", "plugs", "outlets", "all outlets"): {"plug", "switch"},
        ("all blinds", "blinds", "curtains", "all curtains", "shades", "all shades"): {"blind", "curtain"},
        ("all bots", "bots"): {"bot"},
        ("everything", "all devices", "all"): None,
    }
    for phrases, types in group_map.items():
        if t in phrases:
            if types is None:
                return 100, list(devices)
            return 100, [d for d in devices if (d.get("device_type") or "").lower() in types]

    target_tokens = set(re.findall(r"[a-z0-9]+", t)) - _FILLER
    if not target_tokens:
        target_tokens = set(re.findall(r"[a-z0-9]+", t))

    scored: list[tuple[int, dict[str, Any]]] = []
    for d in devices:
        candidates = [d.get("name", "")] + [a.strip() for a in (d.get("aliases") or "").split(",") if a.strip()]
        best = 0
        for c in candidates:
            cn = _clean_target(c)
            if not cn:
                continue
            if cn == t:
                best = max(best, 100)
            elif t in cn or cn in t:
                best = max(best, 75)
            else:
                ct = set(re.findall(r"[a-z0-9]+", cn)) - _FILLER
                if ct and target_tokens:
                    overlap = len(ct & target_tokens)
                    if overlap:
                        score = int((overlap / max(len(ct), len(target_tokens))) * 60)
                        best = max(best, score)
        if best >= 40:
            scored.append((best, d))
    if not scored:
        return 0, []
    scored.sort(key=lambda x: x[0], reverse=True)
    top_score = scored[0][0]
    if top_score >= 75:
        return top_score, [d for s, d in scored if s == top_score][:3]
    return top_score, [scored[0][1]]


def match_devices(devices: list[dict[str, Any]], target: str) -> list[dict[str, Any]]:
    t = target.strip().lower()
    if not t or not devices:
        return []

    top_score, single_matches = _match_devices_single(devices, t)
    if top_score < 100 and (re.search(r"\s+and\s+", t) or "," in t):
        sub_targets = [s.strip() for s in re.split(r"\s*(?:,\s*and\s+|\s+and\s+|,\s*)", t) if s.strip()]
        if len(sub_targets) > 1:
            combined: list[dict[str, Any]] = []
            seen_keys: set[tuple[Any, Any, Any]] = set()
            for sub in sub_targets:
                _sc, matched = _match_devices_single(devices, sub)
                for d in matched:
                    key = (d.get("id"), d.get("provider"), d.get("external_id"))
                    if key not in seen_keys:
                        seen_keys.add(key)
                        combined.append(d)
            if combined:
                return combined
    return single_matches


# ---------------------------------------------------------------------------
# Provider Drivers: SwitchBot, Tuya (Lloyd's Smart + Blinds), Kasa, Webhook
# ---------------------------------------------------------------------------
def _switchbot_headers(token: str, secret: str) -> dict[str, str]:
    nonce = str(uuid.uuid4())
    t = str(int(round(time.time() * 1000)))
    data = f"{token}{t}{nonce}".encode("utf-8")
    sign = base64.b64encode(hmac.new(secret.encode("utf-8"), data, digestmod=hashlib.sha256).digest()).decode("utf-8")
    return {
        "Authorization": token,
        "Content-Type": "application/json; charset=utf8",
        "t": t,
        "sign": sign,
        "nonce": nonce,
    }


def _switchbot_type(raw_type: str) -> str:
    low = (raw_type or "").lower()
    if "curtain" in low or "blind" in low or "roller" in low:
        return "blind"
    if "bulb" in low or "light" in low or "strip" in low:
        return "light"
    if "plug" in low:
        return "plug"
    if "bot" in low:
        return "bot"
    return "switch"


async def _switchbot_discover(cfg: dict[str, str]) -> list[dict[str, Any]]:
    tok, sec = cfg.get("switchbot_token", ""), cfg.get("switchbot_secret", "")
    if not tok or not sec:
        raise RuntimeError("SwitchBot token and secret are required")
    async with httpx.AsyncClient(timeout=20) as client:
        r = await client.get("https://api.switch-bot.com/v1.1/devices", headers=_switchbot_headers(tok, sec))
    if r.status_code != 200:
        raise RuntimeError(f"SwitchBot HTTP {r.status_code}: {r.text[:200]}")
    data = r.json()
    if data.get("statusCode") not in (100, None):
        raise RuntimeError(f"SwitchBot error: {data.get('message') or data}")
    body = data.get("body") or {}
    out: list[dict[str, Any]] = []
    for d in body.get("deviceList") or []:
        out.append(
            {
                "name": d.get("deviceName") or d.get("deviceId"),
                "provider": "switchbot",
                "external_id": str(d.get("deviceId")),
                "device_type": _switchbot_type(d.get("deviceType", "")),
                "meta_json": json.dumps({"raw_type": d.get("deviceType", "")}),
            }
        )
    for d in body.get("infraredRemoteList") or []:
        out.append(
            {
                "name": d.get("deviceName") or d.get("deviceId"),
                "provider": "switchbot",
                "external_id": str(d.get("deviceId")),
                "device_type": _switchbot_type(d.get("remoteType", "switch")),
                "meta_json": json.dumps({"remote_type": d.get("remoteType", ""), "ir": True}),
            }
        )
    return out


async def _switchbot_exec(dev: dict[str, Any], action: str, value: int | None, cfg: dict[str, str]) -> tuple[bool, str]:
    tok, sec = cfg.get("switchbot_token", ""), cfg.get("switchbot_secret", "")
    if not tok or not sec:
        return False, "SwitchBot credentials missing"
    dtype = (dev.get("device_type") or "switch").lower()
    command = "turnOn"
    param: Any = "default"
    cmd_type = "command"

    if action == "on":
        command = "turnOn"
    elif action == "off":
        command = "turnOff"
    elif action == "open":
        command = "turnOn" if dtype not in ("blind", "curtain") else "setPosition"
        param = "default" if dtype not in ("blind", "curtain") else "0,ff,0"
    elif action == "close":
        command = "turnOff" if dtype not in ("blind", "curtain") else "setPosition"
        param = "default" if dtype not in ("blind", "curtain") else "0,ff,100"
    elif action == "press":
        command = "press" if dtype == "bot" else "turnOn"
    elif action == "stop":
        command = "pause"
    elif action == "set_level" and value is not None:
        if dtype in ("blind", "curtain"):
            command = "setPosition"
            param = f"0,ff,{100 - value}"
        else:
            command = "setBrightness"
            param = max(1, min(100, value))

    async with httpx.AsyncClient(timeout=20) as client:
        r = await client.post(
            f"https://api.switch-bot.com/v1.1/devices/{dev['external_id']}/commands",
            headers=_switchbot_headers(tok, sec),
            json={"command": command, "parameter": param, "commandType": cmd_type},
        )
    if r.status_code != 200:
        return False, f"SwitchBot HTTP {r.status_code}: {r.text[:180]}"
    body = r.json()
    ok = body.get("statusCode") == 100
    return ok, f"{command} ({body.get('message', 'ok')})"


def _tuya_sign(access_id: str, secret: str, method: str, path_qs: str, body_str: str = "", access_token: str = "") -> dict[str, str]:
    t = str(int(time.time() * 1000))
    content_hash = hashlib.sha256(body_str.encode("utf-8")).hexdigest()
    string_to_sign = f"{method.upper()}\n{content_hash}\n\n{path_qs}"
    sign_str = f"{access_id}{access_token}{t}{string_to_sign}"
    sign = hmac.new(secret.encode("utf-8"), sign_str.encode("utf-8"), hashlib.sha256).hexdigest().upper()
    headers = {
        "client_id": access_id,
        "sign": sign,
        "t": t,
        "sign_method": "HMAC-SHA256",
        "Content-Type": "application/json",
    }
    if access_token:
        headers["access_token"] = access_token
    return headers


def _tuya_type(category: str, name: str) -> str:
    c = (category or "").lower()
    n = (name or "").lower()
    if c in ("cl", "clkg", "curtain", "blind") or "blind" in n or "curtain" in n or "shade" in n:
        return "blind"
    if c in ("dj", "dd", "fwl", "dc", "xdd") or "bulb" in n or "light" in n or "lamp" in n:
        return "light"
    if c in ("cz", "pc") or "plug" in n:
        return "plug"
    return "switch"


async def _tuya_token(client: httpx.AsyncClient, base: str, aid: str, sec: str) -> str:
    path_qs = "/v1.0/token?grant_type=1"
    r = await client.get(base + path_qs, headers=_tuya_sign(aid, sec, "GET", path_qs))
    if r.status_code != 200:
        raise RuntimeError(f"Tuya token HTTP {r.status_code}: {r.text[:180]}")
    body = r.json()
    if not body.get("success"):
        raise RuntimeError(f"Tuya auth error: {body.get('msg') or body}")
    return body["result"]["access_token"]


async def _tuya_discover(cfg: dict[str, str]) -> list[dict[str, Any]]:
    aid = cfg.get("tuya_access_id", "")
    sec = cfg.get("tuya_access_secret", "")
    uid = cfg.get("tuya_uid", "")
    base = TUYA_ENDPOINTS.get(cfg.get("tuya_region", "us"), TUYA_ENDPOINTS["us"])
    if not aid or not sec or not uid:
        raise RuntimeError("Tuya Access ID, Access Secret, and User UID are required")
    async with httpx.AsyncClient(timeout=20) as client:
        tok = await _tuya_token(client, base, aid, sec)
        path_qs = f"/v1.0/users/{uid}/devices"
        r = await client.get(base + path_qs, headers=_tuya_sign(aid, sec, "GET", path_qs, access_token=tok))
    if r.status_code != 200:
        raise RuntimeError(f"Tuya HTTP {r.status_code}: {r.text[:200]}")
    body = r.json()
    if not body.get("success"):
        raise RuntimeError(f"Tuya error: {body.get('msg') or body}")
    out: list[dict[str, Any]] = []
    for d in body.get("result") or []:
        name = d.get("name") or d.get("id")
        cat = d.get("category") or ""
        out.append(
            {
                "name": name,
                "provider": "tuya",
                "external_id": str(d.get("id")),
                "device_type": _tuya_type(cat, name),
                "meta_json": json.dumps({"category": cat, "product_name": d.get("product_name", "")}),
            }
        )
    return out


async def _tuya_exec(dev: dict[str, Any], action: str, value: int | None, cfg: dict[str, str]) -> tuple[bool, str]:
    aid = cfg.get("tuya_access_id", "")
    sec = cfg.get("tuya_access_secret", "")
    base = TUYA_ENDPOINTS.get(cfg.get("tuya_region", "us"), TUYA_ENDPOINTS["us"])
    if not aid or not sec:
        return False, "Tuya credentials missing"
    dtype = (dev.get("device_type") or "switch").lower()

    if dtype in ("blind", "curtain"):
        if action in ("open", "on"):
            commands = [{"code": "control", "value": "open"}]
        elif action in ("close", "off"):
            commands = [{"code": "control", "value": "close"}]
        elif action == "stop":
            commands = [{"code": "control", "value": "stop"}]
        elif action == "set_level" and value is not None:
            commands = [{"code": "percent_control", "value": max(0, min(100, value))}]
        else:
            commands = [{"code": "control", "value": "open"}]
    elif dtype == "light":
        if action in ("on", "open", "press"):
            commands = [{"code": "switch_led", "value": True}]
        elif action in ("off", "close"):
            commands = [{"code": "switch_led", "value": False}]
        elif action == "set_level" and value is not None:
            if value <= 0:
                commands = [{"code": "switch_led", "value": False}]
            else:
                commands = [
                    {"code": "switch_led", "value": True},
                    {"code": "bright_value_v2", "value": int(10 + value * 9.9)},
                ]
        else:
            commands = [{"code": "switch_led", "value": True}]
    else:
        commands = [{"code": "switch_1", "value": action in ("on", "open", "press")}]

    payload = json.dumps({"commands": commands})
    path_qs = f"/v1.0/iot-03/devices/{dev['external_id']}/commands"
    async with httpx.AsyncClient(timeout=20) as client:
        tok = await _tuya_token(client, base, aid, sec)
        r = await client.post(
            base + path_qs,
            headers=_tuya_sign(aid, sec, "POST", path_qs, body_str=payload, access_token=tok),
            content=payload,
        )
    if r.status_code != 200:
        return False, f"Tuya HTTP {r.status_code}: {r.text[:180]}"
    body = r.json()
    ok = bool(body.get("success"))
    return ok, f"{commands[0]['code']}={commands[0]['value']}" if ok else str(body.get("msg") or body)[:180]


_KASA_TOKEN_CACHE: dict[str, tuple[str, str, float]] = {}


def _kasa_qs(tid: str, token: str = "") -> str:
    qs = f"appName=Tapo_Android&termID={tid}&appVer=3.10.506&ospf=Android+14&netType=wifi&locale=en_US"
    return f"{qs}&token={token}" if token else qs


async def _kasa_login(client: httpx.AsyncClient, email: str, password: str) -> tuple[str, str]:
    tid = str(uuid.uuid4())
    payload = {
        "method": "login",
        "params": {
            "appType": "Tapo_Android",
            "appVersion": "3.10.506",
            "cloudUserName": email,
            "cloudPassword": password,
            "terminalUUID": tid,
            "refreshTokenNeeded": True,
        },
    }
    r = await client.post(f"https://wap.tplinkcloud.com?{_kasa_qs(tid)}", json=payload)
    if r.status_code != 200:
        raise RuntimeError(f"Kasa login HTTP {r.status_code}")
    body = r.json()
    if body.get("error_code") != 0:
        raise RuntimeError(f"Kasa login error: {body.get('msg') or body.get('error_code')}")
    return body["result"]["token"], tid


async def _kasa_get_token(
    client: httpx.AsyncClient,
    email: str,
    password: str,
    force_refresh: bool = False,
) -> tuple[str, str]:
    cached = _KASA_TOKEN_CACHE.get(email)
    now = time.monotonic()
    if cached and not force_refresh and (now - cached[2]) < 21600.0:
        return cached[0], cached[1]
    tok, tid = await _kasa_login(client, email, password)
    _KASA_TOKEN_CACHE[email] = (tok, tid, now)
    return tok, tid


async def _kasa_discover(cfg: dict[str, str]) -> list[dict[str, Any]]:
    email, pw = cfg.get("kasa_email", ""), cfg.get("kasa_password", "")
    if not email or not pw:
        raise RuntimeError("Kasa email and password are required")
    async with httpx.AsyncClient(timeout=20) as client:
        tok, tid = await _kasa_login(client, email, pw)
        r = await client.post(
            f"https://wap.tplinkcloud.com?{_kasa_qs(tid, tok)}",
            json={"method": "getDeviceList"},
        )
    if r.status_code != 200:
        raise RuntimeError(f"Kasa HTTP {r.status_code}")
    body = r.json()
    if body.get("error_code") != 0:
        raise RuntimeError(f"Kasa error: {body.get('msg') or body.get('error_code')}")
    out: list[dict[str, Any]] = []
    for d in (body.get("result") or {}).get("deviceList") or []:
        name = d.get("alias") or d.get("deviceName") or d.get("deviceId")
        model = (d.get("deviceModel") or "").upper()
        is_bulb = model.startswith(("KL", "LB"))
        dtype = "light" if (is_bulb or "lamp" in name.lower() or "light" in name.lower()) else "plug"
        out.append(
            {
                "name": name,
                "provider": "kasa",
                "external_id": str(d.get("deviceId")),
                "device_type": dtype,
                "meta_json": json.dumps(
                    {
                        "appServerUrl": d.get("appServerUrl", "https://use1-wap.tplinkcloud.com"),
                        "model": d.get("deviceModel", ""),
                        "is_bulb": is_bulb,
                    }
                ),
            }
        )
    return out


async def _kasa_exec(dev: dict[str, Any], action: str, value: int | None, cfg: dict[str, str]) -> tuple[bool, str]:
    email, pw = cfg.get("kasa_email", ""), cfg.get("kasa_password", "")
    if not email or not pw:
        return False, "Kasa credentials missing"
    meta = json.loads(dev.get("meta_json") or "{}")
    server_url = meta.get("appServerUrl") or "https://use1-wap.tplinkcloud.com"
    is_bulb = bool(meta.get("is_bulb"))
    on_off = 0 if action in ("off", "close") else 1
    if is_bulb:
        req_data: dict[str, Any] = {
            "smartlife.iot.smartbulb.lightingservice": {
                "transition_light_state": (
                    {"on_off": 1, "brightness": max(1, min(100, value))}
                    if action == "set_level" and value is not None and value > 0
                    else {"on_off": 0 if action == "set_level" else on_off}
                )
            }
        }
    else:
        req_data = {"system": {"set_relay_state": {"state": on_off}}}

    async with httpx.AsyncClient(timeout=20) as client:
        tok, tid = await _kasa_get_token(client, email, pw)
        r = await client.post(
            f"{server_url}?{_kasa_qs(tid, tok)}",
            json={
                "method": "passthrough",
                "params": {"deviceId": dev["external_id"], "requestData": json.dumps(req_data)},
            },
        )
        if r.status_code != 200:
            return False, f"Kasa HTTP {r.status_code}"
        body = r.json()
        if body.get("error_code") in (-20651, -20652, -20675):
            tok, tid = await _kasa_get_token(client, email, pw, force_refresh=True)
            r = await client.post(
                f"{server_url}?{_kasa_qs(tid, tok)}",
                json={
                    "method": "passthrough",
                    "params": {"deviceId": dev["external_id"], "requestData": json.dumps(req_data)},
                },
            )
            if r.status_code != 200:
                return False, f"Kasa HTTP {r.status_code}"
            body = r.json()
    ok = body.get("error_code") == 0
    return ok, ("on" if on_off else "off") if ok else str(body.get("msg") or body.get("error_code"))


async def _webhook_exec(dev: dict[str, Any], action: str, value: int | None) -> tuple[bool, str]:
    meta = json.loads(dev.get("meta_json") or "{}")
    url = ""
    if action in ("off", "close"):
        url = meta.get("off_url") or meta.get("url") or ""
    elif action in ("on", "open", "press"):
        url = meta.get("on_url") or meta.get("press_url") or meta.get("url") or ""
    else:
        url = meta.get("url") or meta.get("on_url") or ""
    if not url:
        return False, f"No webhook URL configured for action '{action}'"
    if value is not None:
        url = url.replace("{value}", str(value))
    method = (meta.get("method") or "GET").upper()
    async with httpx.AsyncClient(timeout=15, follow_redirects=True) as client:
        r = await (client.post(url) if method == "POST" else client.get(url))
    return (200 <= r.status_code < 300), f"HTTP {r.status_code}"


async def discover_and_save(db_fn: Callable, provider: str) -> dict[str, Any]:
    cfg = get_config(db_fn)
    p = provider.lower().strip()
    if p == "switchbot":
        found = await _switchbot_discover(cfg)
    elif p == "tuya":
        found = await _tuya_discover(cfg)
    elif p == "kasa":
        found = await _kasa_discover(cfg)
    else:
        raise ValueError(f"Unsupported provider: {provider}")

    with db_fn() as conn:
        for d in found:
            conn.execute(
                """INSERT INTO smarthome_devices(name, provider, external_id, device_type, meta_json)
                   VALUES (?, ?, ?, ?, ?)
                   ON CONFLICT(provider, external_id) DO UPDATE SET
                     name=excluded.name, device_type=excluded.device_type, meta_json=excluded.meta_json""",
                (d["name"], d["provider"], d["external_id"], d["device_type"], d["meta_json"]),
            )
    return {"ok": True, "provider": p, "discovered": len(found), "devices": found}


async def execute_device_action(
    db_fn: Callable,
    dev: dict[str, Any],
    action: str,
    value: int | None = None,
    transcript: str = "",
    command: str = "",
) -> dict[str, Any]:
    cfg = get_config(db_fn)
    prov = (dev.get("provider") or "").lower()
    try:
        if prov == "switchbot":
            ok, detail = await _switchbot_exec(dev, action, value, cfg)
        elif prov == "tuya":
            ok, detail = await _tuya_exec(dev, action, value, cfg)
        elif prov == "kasa":
            ok, detail = await _kasa_exec(dev, action, value, cfg)
        elif prov == "webhook":
            ok, detail = await _webhook_exec(dev, action, value)
        else:
            ok, detail = False, f"Unknown provider: {prov}"
    except Exception as e:
        ok, detail = False, str(e)[:240]

    with db_fn() as conn:
        conn.execute(
            """INSERT INTO smarthome_logs(transcript, command, device_name, action, ok, detail)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (transcript[:400], command[:200], dev.get("name", ""), action if value is None else f"{action} {value}%", 1 if ok else 0, detail[:240]),
        )
    return {"device": dev.get("name", ""), "provider": prov, "action": action, "value": value, "ok": ok, "detail": detail}


async def handle_voice_transcript(db_fn: Callable, text: str) -> dict[str, Any] | None:
    global _PENDING_WAKE_TS, _LAST_CMD_TS, _LAST_DEVICES
    cfg = get_config(db_fn)
    wake = cfg.get("wake_word", "cortex")
    now = time.monotonic()
    in_wake_wait = (now - _PENDING_WAKE_TS) <= 8.0
    in_followup = (now - _LAST_CMD_TS) <= 20.0 and bool(_LAST_DEVICES)
    has_wake = parse_wake_commands(text, wake, allow_bare_command=False) is not None
    parsed_list = parse_wake_commands(text, wake, allow_bare_command=(in_wake_wait or in_followup))
    if not parsed_list:
        return None

    if len(parsed_list) == 1 and parsed_list[0]["action"] == "wake_only":
        _PENDING_WAKE_TS = now
        return {"matched": True, "ok": True, "command": "(listening for command)", "wake_only": True}

    with db_fn() as conn:
        devices = [dict(r) for r in conn.execute("SELECT * FROM smarthome_devices ORDER BY id ASC").fetchall()]

    plan: list[tuple[dict[str, Any], str, int | None, str]] = []
    seen_actions: set[tuple[Any, str]] = set()
    errors: list[tuple[str, str, str]] = []

    for c in parsed_list:
        if c["action"] == "wake_only":
            continue
        if c["action"] == "unknown":
            errors.append((c["command"], "unknown", "Unrecognized command phrasing"))
            continue

        if c["target"] in _PRONOUN_TARGETS and in_followup:
            targets = list(_LAST_DEVICES)
        else:
            targets = match_devices(devices, c["target"])

        if not targets:
            msg = f"No device matched '{c['target']}'" if c["target"] else "No target device specified"
            errors.append((c["command"], c["action"], msg))
            continue

        for dev in targets:
            key = (dev.get("id"), c["action"])
            if key not in seen_actions:
                seen_actions.add(key)
                plan.append((dev, c["action"], c["value"], c["command"]))

    if not plan:
        if not has_wake:
            return None
        _PENDING_WAKE_TS = 0.0
        err_cmd, err_act, err_msg = errors[0] if errors else ("", "unknown", "Unrecognized command phrasing")
        with db_fn() as conn:
            conn.execute(
                "INSERT INTO smarthome_logs(transcript, command, device_name, action, ok, detail) VALUES (?, ?, '', ?, 0, ?)",
                (text[:400], err_cmd[:200], err_act, err_msg),
            )
        return {"matched": True, "ok": False, "command": err_cmd, "error": err_msg}

    _PENDING_WAKE_TS = 0.0
    results = list(
        await asyncio.gather(
            *(
                execute_device_action(db_fn, dev, act, val, transcript=text, command=cmd)
                for dev, act, val, cmd in plan
            )
        )
    )
    if errors:
        with db_fn() as conn:
            for err_cmd, err_act, err_msg in errors:
                conn.execute(
                    "INSERT INTO smarthome_logs(transcript, command, device_name, action, ok, detail) VALUES (?, ?, '', ?, 0, ?)",
                    (text[:400], err_cmd[:200], err_act, err_msg),
                )
                results.append(
                    {"device": "", "provider": "", "action": err_act, "value": None, "ok": False, "detail": err_msg}
                )

    _LAST_CMD_TS = time.monotonic()
    last_devs: list[dict[str, Any]] = []
    seen_ids: set[Any] = set()
    for dev, _act, _val, _cmd in plan:
        if dev.get("id") not in seen_ids:
            seen_ids.add(dev.get("id"))
            last_devs.append(dev)
    _LAST_DEVICES = last_devs

    return {
        "matched": True,
        "ok": all(r["ok"] for r in results),
        "command": "; ".join(c["command"] for c in parsed_list if c.get("command")),
        "results": results,
    }
