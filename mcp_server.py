#!/usr/bin/env python3
"""Minimal stdlib MCP stdio server for Cortex (status + voice memory + recordings + smart home)."""
import json
import os
import pathlib
import sys
import urllib.parse
import urllib.request

BASE_DIR = pathlib.Path(__file__).resolve().parent
ENV_PATH = BASE_DIR / ".env"
BASE_URL = os.environ.get("CORTEX_URL", "http://127.0.0.1:8013").rstrip("/")
LATEST_FRAME_PATH = str(BASE_DIR / "data/live/latest.jpg")
LATEST_CAM_PATH = str(BASE_DIR / "data/live/cam.jpg")


def load_token() -> str:
    if os.environ.get("CORTEX_TOKEN"):
        return os.environ["CORTEX_TOKEN"].strip()
    if os.environ.get("PHONE_HUB_TOKEN"):
        return os.environ["PHONE_HUB_TOKEN"].strip()
    if ENV_PATH.exists():
        lines = ENV_PATH.read_text().splitlines()
        for prefix in ("CORTEX_TOKEN=", "PHONE_HUB_TOKEN="):
            for line in lines:
                if line.startswith(prefix):
                    return line.split("=", 1)[1].strip().strip('"').strip("'")
    return ""


def api_get(path: str, params: dict | None = None) -> dict:
    tok = load_token()
    q = dict(params or {})
    if tok:
        q["token"] = tok
    url = f"{BASE_URL}{path}"
    if q:
        url += "?" + urllib.parse.urlencode(q)
    req = urllib.request.Request(url, method="GET")
    with urllib.request.urlopen(req, timeout=15) as r:
        return json.loads(r.read().decode("utf-8"))


def api_post(path: str, body: dict) -> dict:
    tok = load_token()
    url = f"{BASE_URL}{path}"
    if tok:
        url += "?" + urllib.parse.urlencode({"token": tok})
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        method="POST",
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=20) as r:
        return json.loads(r.read().decode("utf-8"))


TOOLS = [
    {
        "name": "cortex_status",
        "description": "Check if screen (/live) or camera (/cam) streams are live, frame ages, and local image paths (data/live/latest.jpg and cam.jpg) so you can view them with read_file.",
        "inputSchema": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "cortex_memory_search",
        "description": "Full-text search across 24/7 voice transcripts, screen/cam recording commentary, and notes stored in Cortex on the VPS.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search query keywords"},
                "source": {"type": "string", "description": "Optional filter: mic_247, screen_recording, cam_recording, note"},
                "limit": {"type": "integer", "description": "Max results (default 20)"},
            },
            "required": [],
        },
    },
    {
        "name": "cortex_memory_recent",
        "description": "List the most recent voice memories and transcripts captured by Cortex.",
        "inputSchema": {
            "type": "object",
            "properties": {"limit": {"type": "integer", "description": "Max items (default 20)"}},
            "required": [],
        },
    },
    {
        "name": "cortex_recordings_list",
        "description": "List recent iPhone screen and camera recordings with duration, status, Google Drive URL, and transcript snippet.",
        "inputSchema": {
            "type": "object",
            "properties": {"limit": {"type": "integer", "description": "Max items (default 20)"}},
            "required": [],
        },
    },
    {
        "name": "cortex_smarthome_state",
        "description": "Get Cortex smart home wake word, configured provider status (SwitchBot, Tuya/Lloyd's, Kasa), devices, and recent command logs.",
        "inputSchema": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "cortex_smarthome_command",
        "description": "Run a natural-language smart home command through Cortex (e.g. 'Cortex, turn off the living room lights' or 'Cortex, open blinds').",
        "inputSchema": {
            "type": "object",
            "properties": {"text": {"type": "string", "description": "Command text including wake word"}},
            "required": ["text"],
        },
    },
]


def handle_call(name: str, args: dict) -> dict:
    if name == "cortex_status":
        h = api_get("/health")
        h["screen_frame_exists"] = os.path.exists(LATEST_FRAME_PATH)
        h["screen_frame_path"] = LATEST_FRAME_PATH if h["screen_frame_exists"] else None
        h["cam_frame_exists"] = os.path.exists(LATEST_CAM_PATH)
        h["cam_frame_path"] = LATEST_CAM_PATH if h["cam_frame_exists"] else None
        return h
    if name == "cortex_memory_search":
        return api_get(
            "/memory/search",
            {"q": args.get("query", ""), "source": args.get("source", ""), "limit": int(args.get("limit", 20))},
        )
    if name == "cortex_memory_recent":
        return api_get("/memory/recent", {"limit": int(args.get("limit", 20))})
    if name == "cortex_recordings_list":
        return api_get("/recordings", {"limit": int(args.get("limit", 20))})
    if name == "cortex_smarthome_state":
        return api_get("/smarthome/state")
    if name == "cortex_smarthome_command":
        return api_post("/smarthome/command", {"text": args.get("text", "")})
    raise ValueError(f"Unknown tool: {name}")


def send(obj: dict) -> None:
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()


def main() -> None:
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except Exception:
            continue
        mid = msg.get("id")
        method = msg.get("method", "")
        params = msg.get("params") or {}
        if method == "initialize":
            send(
                {
                    "jsonrpc": "2.0",
                    "id": mid,
                    "result": {
                        "protocolVersion": "2024-11-05",
                        "capabilities": {"tools": {}},
                        "serverInfo": {"name": "cortex", "version": "1.1.0"},
                    },
                }
            )
        elif method == "notifications/initialized":
            continue
        elif method == "tools/list":
            send({"jsonrpc": "2.0", "id": mid, "result": {"tools": TOOLS}})
        elif method == "tools/call":
            try:
                out = handle_call(params.get("name", ""), params.get("arguments") or {})
                send(
                    {
                        "jsonrpc": "2.0",
                        "id": mid,
                        "result": {"content": [{"type": "text", "text": json.dumps(out, indent=2)}]},
                    }
                )
            except Exception as e:
                send(
                    {
                        "jsonrpc": "2.0",
                        "id": mid,
                        "result": {
                            "content": [{"type": "text", "text": f"Error: {e}"}],
                            "isError": True,
                        },
                    }
                )
        elif mid is not None:
            send({"jsonrpc": "2.0", "id": mid, "error": {"code": -32601, "message": f"Method not found: {method}"}})


if __name__ == "__main__":
    main()
