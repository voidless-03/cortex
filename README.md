# Cortex

Self-hosted personal screen & camera companion, local Whisper & RapidOCR memory engine, private Google Drive uploader, smart-home controller, and MCP server — zero cloud transcription fees.

## Features

- **RTMP Screen & Camera Ingest (`MediaMTX`):** Stream iOS/desktop screen (`/live/<key>`) or camera (`/cam/<key>`) straight to your own server in crash-safe fragmented MP4 (`10m` segments), with token-authenticated hooks and zero public playback.
- **Local Screen Activity Memory (`RapidOCR` + optional `OFA`):** Samples keyframes from each screen recording, strips status-bar/keyboard noise, deduplicates near-identical frames (Jaccard + optional OFA `/v1/cluster`), classifies app/activity categories (optional OFA `/v1/decide`), and masks sensitive PII (card numbers, OTP codes, and optional OFA `/v1/span-ops`).
- **Local Video Transcription (`faster-whisper`):** Extracts audio from recordings and transcribes speech locally on CPU with Silero VAD silence-skipping (`large-v3-turbo` by default). Discards tiny noise fragments (< 4 words) and merges spoken transcripts with visual screen context.
- **Mobile-First 4-Tab Dashboard (`Memory | Live | Home | Videos`):**
  - **Memory:** Full-text SQLite FTS5 search, local timezone formatting, sticky day headers, and date-range filters.
  - **Live:** Live frame previews with automatic refresh while streaming.
  - **Videos:** Recording metadata, transcripts, and Google Drive links (hidden automatically when Private Drive mode is enabled).
  - **Home:** Smart-home control for **SwitchBot**, **Tuya / Smart Life**, **TP-Link Kasa**, and **custom webhooks**, with wake-word + multi-command parsing.
  - **Awake Toggle:** Built-in Screen Wake Lock pill in the top bar for keeping mobile browsers awake while streaming.
- **Google Drive Sync (including Private Owner-Only Mode):** Uploads finished recordings to Google Drive and deletes local copies immediately. Optional `/auth/google/screen` flow uses least-privilege `drive.file` scope so a separate Google account can receive uploads into its own private `Cortex` folder with zero links exposed on the dashboard.
- **MCP Server (`mcp_server.py`):** Stdio JSON-RPC server exposing status, memory search/recent, recordings list, and smart-home tools for AI assistants.

## Quickstart

```bash
cp .env.example .env
# Edit .env with strong random values for CORTEX_TOKEN and RTMP_STREAM_KEY

docker compose up -d --build
```

- Dashboard: `http://localhost:8013/?token=<CORTEX_TOKEN>`
- Screen RTMP URL: `rtmp://<your-host>:1935/live` with stream key `<RTMP_STREAM_KEY>`
- Camera RTMP URL: `rtmp://<your-host>:1935/cam` with stream key `<RTMP_STREAM_KEY>`

For production, place `cortex-api` behind HTTPS (e.g. Nginx/Caddy with `X-Robots-Tag: noindex, nofollow`) and keep `1935/tcp` reachable only from your devices.

## Optional: Connecting One For All (OFA)

Set `OFA_URL` (and `OFA_API_KEY` if enabled) in `.env` to enable zero-output-token activity classification (`/v1/decide`), semantic frame deduplication (`/v1/cluster`), and PII redaction (`/v1/span-ops`). If your OFA container runs on a separate Docker network, attach `cortex-api` using a local `docker-compose.override.yml`.

## Optional: MCP Server

```json
{
  "mcpServers": {
    "cortex": {
      "command": "python3",
      "args": ["/path/to/cortex/mcp_server.py"],
      "env": {
        "CORTEX_URL": "http://127.0.0.1:8013",
        "CORTEX_TOKEN": "<CORTEX_TOKEN>"
      }
    }
  }
}
```

## License

[MIT](LICENSE)
