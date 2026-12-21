#!/usr/bin/env python3
"""Voice bridge: mic -> whisper -> text -> model routing -> TTS -> audio.

WebSocket server on port 8092.
Routes: body model (8093) for casual chat, brain (10.0.0.1:8080) for complex requests.

Multi-client event forwarding:
  - HUD clients register via {type: "registerHud"}
  - wake-word-detector sends events via {type: "wakeWord"} etc.
  - Events are broadcast to all registered HUD clients

Detector support (Phase 2):
  - detectorCommand messages relayed to detector-server on :18765
  - faceDetected events polled from /tmp/hound-detection.json and forwarded to HUD clients
  - Motion alert: starts/stops motion-alert.py --loop subprocess, feeds DETECT on faceDetected
"""
import asyncio
import websockets
import aiohttp
import base64
import json
import os
import re
import subprocess
import tempfile
import time
from typing import Set

WHISPER_URL = "http://localhost:8090/inference"
TTS_URL = "http://localhost:8091/speak"
BODY_MODEL_URL = "http://localhost:8093/v1/chat/completions"
BRAIN_MODEL_URL = "http://10.0.0.1:8080/v1/chat/completions"
PORT = 8092
WHISPER_TIMEOUT = aiohttp.ClientTimeout(total=30.0)
MODEL_TIMEOUT = aiohttp.ClientTimeout(total=60.0)
BRAIN_MODEL_TIMEOUT = aiohttp.ClientTimeout(total=240.0)
CAMERA_MODEL_TIMEOUT = aiohttp.ClientTimeout(total=120.0)

# ── Ollie link (Phase C) ──
# Escalations are forwarded to the brain gateway; the real ollie profile answers.
# Every failure maps to OLLIE_FAIL_LINE — plain, per OTTO-GUIDE §5.
OLLIE_URL = "http://10.0.0.1:8090/api/escalate"
OLLIE_TIMEOUT = aiohttp.ClientTimeout(total=200.0)
OLLIE_FAIL_LINE = "Ollie is not available right now."
SPOKEN_MAX_CHARS = 450
BRAIN_MODELS_URL = "http://10.0.0.1:8080/v1/models"

# ── Deterministic intent layer (Phase B) ──
# The user's words (whisper transcript or typed text) are classified BEFORE the model
# is called. A matched intent fires the HUD command directly and speaks a fixed
# confirmation — the model is not consulted (SPEC-otto-intent.md D1/D2).
# Word-boundary matching: "unlock the screen" must NOT match "lock the screen".
# Order matters: more specific patterns first.
INTENT_TRIGGERS = {
    "lock screen": "lockScreen",
    "lock the screen": "lockScreen",
    "locking the screen": "lockScreen",
    "lock the hud": "lockScreen",
    "locking the hud": "lockScreen",
    "start recording": "startRecording",
    "start the recording": "startRecording",
    "starting the recording": "startRecording",
    "stop recording": "stopRecording",
    "stop the recording": "stopRecording",
    "stopping the recording": "stopRecording",
    "show camera": "showCamera",
    "show the camera": "showCamera",
    "show you the camera": "showCamera",
    "show me the camera": "showCamera",
    "showing the camera": "showCamera",
    "show vault": "showVault",
    "show the vault": "showVault",
    "show you the vault": "showVault",
    "show me the vault": "showVault",
    "showing the vault": "showVault",
    "switch theme": "switchTheme",
    "switch the theme": "switchTheme",
    "switching the theme": "switchTheme",
    "toggle theme": "switchTheme",
}
INTENT_REGEXES = [
    (re.compile(r"\b" + re.escape(phrase) + r"\b"), command)
    for phrase, command in INTENT_TRIGGERS.items()
]
NEGATIONS = ("don't", "dont", "do not", "never")
ESCALATION_LINE = "I will ask the main AI."
ESCALATION_VARIANTS = ("i will ask the main ai", "i'll ask the main ai")
INTENT_CONFIRMATIONS = {
    "showCamera": "Showing the camera.",
    "showVault": "Showing the vault.",
    "lockScreen": "Locking the screen.",
    "startRecording": "Starting the recording.",
    "stopRecording": "Stopping the recording.",
    "switchTheme": "Switching the theme.",
}


def _normalize_utterance(text: str) -> str:
    """Lowercase, strip punctuation (apostrophes kept, so 'don't' survives)."""
    lower = re.sub(r"[^a-z0-9\s']", " ", text.lower())
    return re.sub(r"\s+", " ", lower).strip()


def _negated_before(norm: str, match_start: int) -> bool:
    """True if a negation word sits right before the match (at most one word between)."""
    before = norm[:match_start].rstrip()
    for neg in NEGATIONS:
        if before.endswith(neg):
            return True
        if re.search(rf"\b{re.escape(neg)}\b\s+\w+\s*$", before):
            return True
    return False


def _classify_intent(text: str) -> str | None:
    """Classify the user's words into a HUD command. Deterministic, pre-model.

    Returns the voiceCommand value (see lib/voice-commands.ts) or None (fall
    through to the model path). First match wins; one intent per utterance
    (guide: one thing at a time). Negated matches are skipped.
    """
    norm = _normalize_utterance(text)
    if not norm:
        return None
    for pattern, command in INTENT_REGEXES:
        m = pattern.search(norm)
        if not m or _negated_before(norm, m.start()):
            continue
        print(f"[bridge] intent matched: '{text}' → '{command}'", flush=True)
        _log_interaction("intent", text, command=command)
        return command
    return None


# ── "Ask Ollie" trigger — deterministic escalation fast lane ──
# "ask ollie <statement>" (spoken or typed) skips the 3B model and goes
# straight to Ollie (SPEC: .hermes/plans/FEATURE-ask-ollie.md). Detection is
# on normalized text with word boundaries ("ask oliver" must not match) and
# the intent layer's negation guard. The model-decided escalation path
# (_is_escalation below) stays untouched.
ASK_OLLIE_RE = re.compile(r"\bask ollie\b")
ASK_OLLIE_CONFIRM = "Asking Ollie."
ASK_OLLIE_EMPTY = "Go on, what do you need."


def _extract_ask_ollie(text: str) -> str | None:
    """Return the statement after a word-boundary 'ask ollie' match, or None.

    '' means the bare trigger (no statement): speak ASK_OLLIE_EMPTY, no call.
    First match wins; negated matches are skipped (same guards as the intent
    layer). The statement is normalized text: lowercase, punctuation-free.
    """
    norm = _normalize_utterance(text)
    if not norm:
        return None
    m = ASK_OLLIE_RE.search(norm)
    if not m or _negated_before(norm, m.start()):
        return None
    print(f"[bridge] ask-ollie trigger: '{text}'", flush=True)
    return norm[m.end():].strip()


def _is_escalation(reply: str) -> bool:
    """True if the model reply is the escalation line (case/punctuation tolerant).

    Phase C wires the Ollie link to this predicate.
    """
    norm = _normalize_utterance(reply)
    return any(v in norm for v in ESCALATION_VARIANTS)


async def ask_ollie(question: str) -> str:
    """Forward an escalated question to Ollie on the brain (SPEC-otto-ollie-link).

    Always returns a speakable string: the answer, or OLLIE_FAIL_LINE on any
    failure (timeout, connection refused, non-200, empty). Never raises.
    """
    try:
        async with aiohttp.ClientSession(timeout=OLLIE_TIMEOUT) as session:
            async with session.post(OLLIE_URL, json={"question": question}) as resp:
                if resp.status != 200:
                    print(f"[bridge] Ollie link failed: HTTP {resp.status}", flush=True)
                    _log_interaction("failure", question, error=f"HTTP {resp.status}")
                    return OLLIE_FAIL_LINE
                result = await resp.json()
                answer = (result.get("answer") or "").strip()
                if not answer:
                    print("[bridge] Ollie link failed: empty answer", flush=True)
                    _log_interaction("failure", question, error="empty answer")
                    return OLLIE_FAIL_LINE
                print(f"[bridge] Ollie replied ({result.get('elapsed_s')}s): '{answer[:200]}'", flush=True)
                _log_interaction("ollie", answer, elapsed_s=result.get("elapsed_s"))
                return answer
    except Exception as e:
        print(f"[bridge] Ollie link failed: {e}", flush=True)
        _log_interaction("failure", question, error=str(e)[:120])
        return OLLIE_FAIL_LINE


def _cap_spoken(text: str) -> str:
    """Cap spoken text at SPOKEN_MAX_CHARS on a sentence boundary (voice paths only)."""
    if len(text) <= SPOKEN_MAX_CHARS:
        return text
    cut = text[:SPOKEN_MAX_CHARS]
    for sep in (". ", "! ", "? "):
        i = cut.rfind(sep)
        if i > SPOKEN_MAX_CHARS // 2:
            return cut[: i + 1].strip() + "…"
    return cut.rstrip() + "…"


# ── Phase D (memory loop) ──
# Interaction log: one JSONL line per Otto<->user interaction, append-only.
# The file lives on the body OUTSIDE deploy.sh's ITEMS, so it survives deploys.
# The brain's weekly extraction job reads it. Best-effort: logging must never
# break a conversation. No secrets, no audio.
INTERACTIONS_LOG = "/opt/ollie-body/hound-next/interactions.jsonl"
INTERACTIONS_MAX_BYTES = 500 * 1024  # rotate at 500KB -> bounded disk (~1MB max)
_LOG_TRUNC = 200  # per-field char cap


def _log_interaction(kind: str, text: str, **extra) -> None:
    """Append one JSONL line to the body's interaction log (Phase D memory loop)."""
    try:
        rec = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "kind": kind}
        if text:
            rec["text"] = text[:_LOG_TRUNC]
        for k, v in extra.items():
            if v is not None:
                rec[k] = str(v)[:_LOG_TRUNC]
        try:
            if (os.path.exists(INTERACTIONS_LOG)
                    and os.path.getsize(INTERACTIONS_LOG) > INTERACTIONS_MAX_BYTES):
                os.replace(INTERACTIONS_LOG, INTERACTIONS_LOG + ".1")
        except OSError:
            pass
        with open(INTERACTIONS_LOG, "a") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    except Exception:
        pass


_brain_model_cache = {"t": 0.0, "model": "local"}
BRAIN_MODEL_CACHE_TTL = 30


async def _brain_model_id() -> str:
    """Resolve llama-swap's loaded model ID for the brain-model fallback.

    Keeps the last good value (initially 'local') on any failure — no worse than
    the pre-fix behavior.
    """
    now = time.time()
    if now - _brain_model_cache["t"] < BRAIN_MODEL_CACHE_TTL:
        return _brain_model_cache["model"]
    model = _brain_model_cache["model"]
    try:
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=5)) as session:
            async with session.get(BRAIN_MODELS_URL) as resp:
                if resp.status == 200:
                    data = await resp.json()
                    models = [m for m in data.get("data", []) if m.get("id")]
                    if models:
                        loaded = next((m["id"] for m in models
                                       if m.get("status", {}).get("value") == "loaded"), None)
                        model = loaded or models[0]["id"]
    except Exception:
        pass  # keep last known
    _brain_model_cache.update(t=now, model=model)
    return model


_BODY_SYSTEM_PROMPT_DEFAULT = (
    "You are Otto, a home assistant on the HOUND system, running on the body computer. "
    "You handle casual conversation, greetings, simple questions, and status updates. "
    "If a user asks for complex work - coding, research, analysis, writing, or anything "
    "needing computation - say exactly: 'I will ask the main AI.' and nothing more. "
    "Keep responses short, under 3 sentences. "
    "Ollie is the main AI, on the main computer. When you say that line, Ollie takes over and you speak Ollie's answer."
)

# ── Phase D (memory loop) ──
# The prompt is a distilled version of OTTO-GUIDE.md (guide wins). The brain's
# weekly extraction job rewrites otto-prompt.txt; the deploy gate ships it; the
# bridge reads it ONCE at startup (it restarts on every deploy — exactly when
# the file changes). No polling: body CPU budget (AGENTS rule 2).
PROMPT_FILE = "/opt/ollie-body/hound-next/otto-prompt.txt"


def _load_system_prompt() -> str:
    """Load the distilled prompt from PROMPT_FILE; fall back to the built-in default."""
    try:
        with open(PROMPT_FILE) as f:
            text = f.read().strip()
        if text:
            print(f"[bridge] system prompt: file ({len(text)} chars)", flush=True)
            return text
    except OSError:
        pass
    print(f"[bridge] system prompt: built-in ({len(_BODY_SYSTEM_PROMPT_DEFAULT)} chars)", flush=True)
    return _BODY_SYSTEM_PROMPT_DEFAULT


BODY_SYSTEM_PROMPT = _load_system_prompt()

# Multi-client event forwarding
hud_clients: Set[websockets.WebSocketServerProtocol] = set()
event_queue: asyncio.Queue = asyncio.Queue()

# Detector state
detector_last_event = None
detector_last_update = 0
DETECTION_FILE = "/tmp/hound-detection.json"
DETECTION_POLL_INTERVAL = 2.0  # seconds

camera_state = "inactive"

# Wake word control file — written by bridge when HUD sends wakeWordControl
WAKE_WORD_CONTROL_FILE = "/tmp/hound-wake-word-control"  # Track locally to prevent redundant command spam

# Motion alert state
motion_alert_active = False
motion_alert_process = None  # subprocess.Popen of motion-alert.py --loop
motion_alert_last_clip_count = 0  # Track clip count for dedupe


async def convert_webm_to_wav(webm_bytes: bytes) -> bytes:
    try:
        with tempfile.NamedTemporaryFile(suffix='.webm', delete=False) as w:
            w.write(webm_bytes)
            webm_path = w.name
        with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as wav_out:
            wav_path = wav_out.name
        subprocess.run(
            ['ffmpeg', '-y', '-i', webm_path,
             '-acodec', 'pcm_s16le', '-ar', '16000', '-ac', '1', wav_path],
            capture_output=True, timeout=15
        )
        wav_data = open(wav_path, 'rb').read()
        os.unlink(webm_path)
        os.unlink(wav_path)
        return wav_data
    except Exception as e:
        print(f"WebM->WAV convert error: {e}", flush=True)
        return webm_bytes


async def transcribe(audio_bytes: bytes, content_type: str = 'audio/wav') -> str:
    try:
        async with aiohttp.ClientSession(timeout=WHISPER_TIMEOUT) as session:
            data = aiohttp.FormData()
            data.add_field('file', audio_bytes, filename='audio.wav', content_type=content_type)
            data.add_field('response_format', 'json', content_type='text/plain')
            async with session.post(WHISPER_URL, data=data) as resp:
                raw = await resp.read()
                text_only = raw.decode('utf-8', errors='replace')
                if not text_only.strip():
                    return ""
                result = json.loads(text_only)
                return result.get('text', '').strip()
    except json.JSONDecodeError:
        return ""
    except Exception as e:
        return f"error: {e}"


async def synthesize(text: str) -> bytes:
    try:
        async with aiohttp.ClientSession() as session:
            async with session.post(TTS_URL, data=text.encode()) as resp:
                if 'json' in resp.headers.get('Content-Type', ''):
                    return b'{"error": "TTS error"}'
                return await resp.read()
    except Exception as e:
        return f'{{"error": "{e}"}}'.encode()


async def query_model(prompt: str, use_body: bool = True) -> str:
    system_prompt = BODY_SYSTEM_PROMPT
    if not use_body:
        system_prompt = (
            "You are the main AI assistant. Handle complex requests - coding, "
            "research, analysis, writing. Be thorough and helpful."
        )

    url = BODY_MODEL_URL if use_body else BRAIN_MODEL_URL
    model_id = "local" if use_body else await _brain_model_id()
    payload = {
        "model": model_id,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt}
        ],
        "max_tokens": 512,
        "temperature": 0.7,
        "stream": False
    }

    try:
        async with aiohttp.ClientSession(timeout=(BRAIN_MODEL_TIMEOUT if not use_body else MODEL_TIMEOUT)) as session:
            async with session.post(url, json=payload) as resp:
                if resp.status != 200:
                    return f"error: model returned {resp.status}"
                result = await resp.json()
                return result['choices'][0]['message']['content']
    except aiohttp.ClientConnectorError:
        if use_body:
            return await query_model(prompt, use_body=False)
        return "error: no model available"
    except asyncio.TimeoutError:
        if use_body:
            return await query_model(prompt, use_body=False)
        return "error: model timed out"
    except Exception as e:
        return f"error: {e}"


# Command name mapping: HUD sends camelCase, detector-server expects lowercase
_COMMAND_MAP = {
    "motionAlertOn": "motionalerton",
    "motionAlertOff": "motionalertoff",
    "startRecording": "startrecording",
    "stopRecording": "stoprecording",
    "start": "start",
    "stop": "stop",
}


def _normalize_command(cmd: str) -> str:
    """Map HUD command names to detector-server expected names."""
    return _COMMAND_MAP.get(cmd, cmd)


async def relay_detector_command(command: str) -> dict:
    """Relay a detector command to the detector-server on :18765."""
    try:
        reader, writer = await asyncio.open_connection("127.0.0.1", 18765, limit=65536)
        writer.write((_normalize_command(command) + "\n").encode())
        await writer.drain()
        try:
            writer.close()
            await writer.wait_closed()
        except Exception:
            pass
        print(f"[bridge] detector command relayed: {command}", flush=True)
        return {"status": "ok", "command": _normalize_command(command)}
    except Exception as e:
        print(f"[bridge] detector command failed: {e}", flush=True)
        return {"status": "error", "detail": str(e)}


async def handle_wake_word_control(command: str) -> dict:
    """Write wake word start/stop to the detector control file."""
    try:
        with open(WAKE_WORD_CONTROL_FILE, "w") as f:
            f.write(command)
        print(f"[bridge] wakeWordControl: {command}", flush=True)
        return {"status": "ok", "command": _normalize_command(command)}
    except Exception as e:
        print(f"[bridge] wakeWordControl failed: {e}", flush=True)
        return {"status": "error", "detail": str(e)}


async def handle_camera_command(command: str) -> dict:
    """Toggle MJPEG stream via the local control endpoint on :8085."""
    try:
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=5.0)) as session:
            async with session.get(f"http://127.0.0.1:8085/{command}") as resp:
                text = await resp.text()
                print(f"[bridge] mjpeg {command}: {text}", flush=True)
                return {"status": "ok", "command": command, "mjpeg": text}
    except Exception as e:
        print(f"[bridge] mjpeg {command} failed: {e}", flush=True)
        return {"status": "error", "command": command, "detail": str(e)}


async def capture_frame() -> str | None:
    """Grab one JPEG frame from MJPEG stream, return base64 data URL.

    The MJPEG server (mjpeg-stream.py) handles frame resolution; bridge
    just encodes whatever it receives.

    Uses aiohttp for non-blocking I/O so asyncio.wait_for() can enforce the timeout.
    """
    try:
        SOI = b"\xff\xd8"
        EOI = b"\xff\xd9"
        MAX_BUF = 5 * 1024 * 1024

        timeout = aiohttp.ClientTimeout(total=10.0)
        async with aiohttp.ClientSession(timeout=timeout) as session:
            async with session.get("http://127.0.0.1:8084/") as resp:
                if resp.status != 200:
                    print(f"[bridge] MJPEG returned {resp.status}", flush=True)
                    return None

                buf = b""
                found = False
                async for chunk in resp.content.iter_any():
                    if not chunk:
                        break
                    buf += chunk
                    if len(buf) > MAX_BUF:
                        print("[bridge] capture_frame: buffer exceeded", flush=True)
                        break

                    start = buf.find(SOI)
                    if start < 0:
                        continue
                    end = buf.find(EOI, start)
                    if end < start + 2:
                        continue

                    # Found a complete JPEG frame — strip to just the frame
                    jpeg_data = buf[start:end + 2]
                    buf = buf[end + 2:]
                    found = True

                    b64 = base64.b64encode(jpeg_data).decode()
                    print(f"[bridge] capture_frame: {len(jpeg_data)} bytes -> {len(b64)} base64", flush=True)
                    return f"data:image/jpeg;base64,{b64}"

                if not found:
                    print("[bridge] capture_frame: no JPEG frame in stream", flush=True)
                    return None
    except asyncio.TimeoutError:
        print("[bridge] capture_frame: timed out after 10s", flush=True)
        return None
    except Exception as e:
        print(f"[bridge] capture_frame error: {e}", flush=True)
        return None


def _is_camera_request(text: str) -> bool:
    """Check if the transcribed text asks the model to describe what it sees."""
    lower = text.lower().strip()
    camera_patterns = [
        "what do you see", "what's in front", "describe what you",
        "what can you see", "tell me what", "what do you see around"
    ]
    return any(p in lower for p in camera_patterns)


POSITIVE_WORDS = ["great", "happy", "good", "awesome", "love", "yes", "perfect", "nice", "wonderful", "cool"]
NEGATIVE_WORDS = ["sorry", "apologize", "error", "problem", "issue", "wrong", "can't", "cannot", "don't", "won't"]
UNCERTAIN_WORDS = ["maybe", " unsure", "not sure", "probably", "could be", "might", "perhaps"]


def _analyze_sentiment(text: str) -> str:
    """Keyword-based sentiment analysis on model reply text.
    Returns: 'positive', 'negative', 'uncertain', or 'neutral'.
    Skips analysis if text is an error or very short."""
    if len(text) < 3 or text.startswith("error"):
        return "neutral"
    lower = text.lower()
    pos_count = sum(1 for w in POSITIVE_WORDS if w in lower)
    neg_count = sum(1 for w in NEGATIVE_WORDS if w in lower)
    unc_count = sum(1 for w in UNCERTAIN_WORDS if w in lower)
    if pos_count > neg_count:
        return "positive"
    elif neg_count > pos_count:
        return "negative"
    elif unc_count > 0:
        return "uncertain"
    return "neutral"


def get_clip_count():
    """Return the number of .mp4 files in the recordings directory."""
    recordings_dir = os.path.expanduser("~/.hound/recordings")
    if not os.path.exists(recordings_dir):
        return 0
    import glob
    return len(glob.glob(os.path.join(recordings_dir, "*.mp4")))


async def start_motion_alert():
    """Start the motion alert recorder subprocess in --loop mode."""
    global motion_alert_process, motion_alert_active
    if motion_alert_process is not None:
        print("[bridge] motion alert already running", flush=True)
        return {"status": "ok", "detail": "already running"}

    recordings_dir = os.path.expanduser("~/.hound/recordings")
    os.makedirs(recordings_dir, exist_ok=True)

    try:
        motion_alert_process = subprocess.Popen(
            ['python3', '/opt/ollie-body/bin/motion-alert.py', '--loop'],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            bufsize=1,
            text=True,
        )
        motion_alert_active = True
        motion_alert_last_clip_count = get_clip_count()
        print("[bridge] motion alert recorder started", flush=True)
        return {"status": "ok"}
    except Exception as e:
        print(f"[bridge] failed to start motion alert: {e}", flush=True)
        motion_alert_process = None
        return {"status": "error", "detail": str(e)}


async def stop_motion_alert():
    """Stop the motion alert recorder subprocess."""
    global motion_alert_process, motion_alert_active
    if motion_alert_process is None:
        print("[bridge] motion alert already stopped", flush=True)
        return {"status": "ok", "detail": "already stopped"}

    try:
        # Send STOP to stdin to signal the poll mode to exit
        motion_alert_process.stdin.write("STOP\n")
        motion_alert_process.stdin.flush()
        try:
            motion_alert_process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            motion_alert_process.terminate()
            motion_alert_process.wait(timeout=3)
        motion_alert_process = None
        motion_alert_active = False
        print("[bridge] motion alert recorder stopped", flush=True)
        return {"status": "ok"}
    except Exception as e:
        print(f"[bridge] failed to stop motion alert: {e}", flush=True)
        try:
            motion_alert_process.kill()
        except Exception:
            pass
        motion_alert_process = None
        motion_alert_active = False
        return {"status": "error", "detail": str(e)}


async def poll_detection_file() -> dict | None:
    """Poll /tmp/hound-detection.json for new events from detector-server."""
    global detector_last_event
    try:
        if not os.path.exists(DETECTION_FILE):
            # Detector stopped / cleared the file (on stop, on freeze, on
            # restart): reset the dedupe cache so a stale event can't be
            # held forever, and the detector's next real event always lands.
            detector_last_event = None
            return None
        with open(DETECTION_FILE, 'r') as f:
            new_event = json.loads(f.read())
        # Only return if event changed
        if new_event != detector_last_event:
            detector_last_event = new_event
            return new_event
    except Exception as e:
        print(f"[bridge] detection poll error: {e}", flush=True)
    return None


async def broadcast_to_hud_clients(message: dict):
    """Broadcast a message to all registered HUD clients."""
    if not hud_clients:
        return
    payload = json.dumps(message)
    closed = set()
    for client in hud_clients:
        try:
            await client.send(payload)
        except websockets.exceptions.ConnectionClosed:
            closed.add(client)
    for client in closed:
        hud_clients.discard(client)


async def detector_poller():
    """Poll the detection file and broadcast new events to HUD clients.

    When face is detected AND motion alert is active, feeds DETECT to
    the motion-alert recorder subprocess.
    """
    global detector_last_update, motion_alert_last_clip_count
    while True:
        try:
            now = asyncio.get_event_loop().time()
            if now - detector_last_update >= DETECTION_POLL_INTERVAL:
                event = await poll_detection_file()
                if event and event.get("type") in ("faceDetected",):
                    print(f"[bridge] forwarding detection: {event.get('status', 'unknown')}", flush=True)
                    await broadcast_to_hud_clients(event)
                    detector_last_update = now

                    # Motion alert: feed DETECT to recorder if active
                    if motion_alert_active and motion_alert_process and motion_alert_process.stdin:
                        try:
                            motion_alert_process.stdin.write("DETECT\n")
                            motion_alert_process.stdin.flush()
                            print("[bridge] motion alert: DETECT sent to recorder", flush=True)
                        except Exception as e:
                            print(f"[bridge] motion alert: failed to send DETECT: {e}", flush=True)

                    # Check for new clips and broadcast count
                    current_count = get_clip_count()
                    if current_count > motion_alert_last_clip_count:
                        print(f"[bridge] motion alert: new clip recorded (count={current_count})", flush=True)
                        motion_alert_last_clip_count = current_count
                        await broadcast_to_hud_clients({
                            "type": "motionAlertCount",
                            "count": current_count,
                        })
            else:
                # Even when not polling detection file, check for new clips
                current_count = get_clip_count()
                if current_count != motion_alert_last_clip_count:
                    motion_alert_last_clip_count = current_count
                    await broadcast_to_hud_clients({
                        "type": "motionAlertCount",
                        "count": current_count,
                    })
        except asyncio.CancelledError:
            break
        except Exception as e:
            print(f"[bridge] detector poller error: {e}", flush=True)
        await asyncio.sleep(0.5)


async def event_forwarder():
    """Listen for events from any client and forward to HUD clients."""
    while True:
        try:
            msg = await event_queue.get()
            await broadcast_to_hud_clients(msg)
            event_queue.task_done()
        except asyncio.CancelledError:
            break
        except Exception as e:
            print(f"Event forwarder error: {e}", flush=True)


async def handle_client(websocket):
    """Handle a single WebSocket client.
    
    All clients can send mic/command/chat messages (like the old bridge).
    HUD clients register via registerHud to receive event forwarding.
    Events from wake-word-detector are forwarded to HUD clients.
    detectorCommand messages are relayed to detector-server.
    wakeWordControl messages are written to the detector control file.
    """
    global camera_state, motion_alert_process, motion_alert_active, motion_alert_last_clip_count
    print(f"Client connected: {websocket.remote_address}", flush=True)
    
    try:
        async for message in websocket:
            try:
                msg = json.loads(message)
            except Exception:
                msg = {}

            msg_type = msg.get('type', '')

            # Register HUD client for event forwarding
            if msg_type == 'registerHud':
                hud_clients.add(websocket)
                print(f"HUD client registered ({len(hud_clients)} total)", flush=True)
                await websocket.send(json.dumps({"type": "registered", "data": "hud"}))
                # Broadcast current motion alert state so the toggle is in sync
                await websocket.send(json.dumps({
                    "type": "motionAlertState",
                    "active": motion_alert_active,
                }))
                await websocket.send(json.dumps({
                    "type": "motionAlertCount",
                    "count": motion_alert_last_clip_count,
                }))
                continue

            # Lock screen HUD ready
            if msg_type == 'hudReady':
                print("HUD ready signal received", flush=True)
                continue

            # Forward events from wake-word-detector to HUD clients
            if msg_type in ('wakeWord', 'faceMatch', 'unlocked'):
                print(f"Event received: {msg_type}", flush=True)
                await event_queue.put(msg)
                continue

            # Camera command — toggle MJPEG stream on body
            if msg_type == 'cameraCommand':
                command = msg.get('command', '')
                
                # Guard: ignore redundant commands to prevent idle-timer spam & feedback loops
                if command == "start" and camera_state == "active":
                    print(f"[bridge] ignoring redundant start", flush=True)
                    await websocket.send(json.dumps({"type": "cameraStatus", "state": "active"}))
                    continue
                if command == "stop" and camera_state == "inactive":
                    print(f"[bridge] ignoring redundant stop", flush=True)
                    await websocket.send(json.dumps({"type": "cameraStatus", "state": "inactive"}))
                    continue
                
                print(f'[bridge] cameraCommand: {command}', flush=True)
                result = await handle_camera_command(command)
                camera_state = "active" if command == "start" else "inactive"
                await broadcast_to_hud_clients(json.dumps({
                    "type": "cameraStatus",
                    "state": camera_state,
                    "status": result.get("status")
                }))
                continue

            # Relay detector commands to detector-server
            # (but motionAlertOn/Off are handled specially — see below)
            if msg_type == 'detectorCommand':
                command = msg.get('command', '')
                print(f"detectorCommand: {command}", flush=True)

                # Motion alert On/Off: start/stop recorder subprocess + relay to detector
                if command in ("motionAlertOn", "motionAlertOff"):
                    print(f"[bridge] motionAlert via detectorCommand: {command}", flush=True)
                    if command == "motionAlertOn":
                        # Start the recorder subprocess
                        result = await start_motion_alert()
                        motion_alert_active = True
                        await websocket.send(json.dumps({
                            "type": "motionAlertState",
                            "active": True,
                            "status": result.get("status")
                        }))
                        # Also relay to detector-server to keep YOLO running
                        await relay_detector_command("motionAlertOn")
                    else:
                        # Stop the recorder subprocess
                        result = await stop_motion_alert()
                        motion_alert_active = False
                        await websocket.send(json.dumps({
                            "type": "motionAlertState",
                            "active": False,
                            "status": result.get("status")
                        }))
                        # Also relay to detector-server to release YOLO
                        await relay_detector_command("motionAlertOff")
                    continue  # Don't also relay to detector — we handled it above

                # Regular detector command — relay as-is
                result = await relay_detector_command(command)
                await websocket.send(json.dumps({
                    "type": "detectorResponse",
                    "command": command,
                    "status": result.get("status")
                }))
                continue

            # Wake word control — tell detector to start/stop listening
            if msg_type == 'wakeWordControl':
                command = msg.get('command', '')
                print(f"wakeWordControl: {command}", flush=True)
                result = await handle_wake_word_control(command)
                await websocket.send(json.dumps({
                    "type": "wakeWordControlResponse",
                    "command": command,
                    "status": result.get("status")
                }))
                # Stop motion alert recording when wake word triggers (face scan phase)
                if command == "stop" and motion_alert_active:
                    await stop_motion_alert()
                    await broadcast_to_hud_clients({
                        "type": "motionAlertState",
                        "active": False,
                    })
                continue

            # Face verification command — run face-verify.py and report result
            if msg_type == 'faceVerifyCommand' and msg.get('command') == 'start':
                print("[bridge] faceVerifyCommand: start", flush=True)
                try:
                    import subprocess as sp, json as j
                    face_result = sp.run(
                        ['/opt/ollie-body/hound-wake-venv/bin/python3',
                         '/opt/ollie-body/hound-next/scripts/face-verify.py',
                         '--snapshot-url', 'http://127.0.0.1:8084/',
                         '--encodings', '/home/ollie/.hound/face_refs/'],
                        capture_output=True, text=True, timeout=15
                    )
                    match_data = {}
                    if os.path.exists('/tmp/face-match.json'):
                        with open('/tmp/face-match.json', 'r') as f:
                            match_data = j.loads(f.read())
                    result_msg = {
                        'type': 'faceMatch',
                        'match': match_data.get('match', False)
                    }
                    if face_result.returncode != 0:
                        result_msg['error'] = face_result.stderr.strip()[:200]
                    await websocket.send(json.dumps(result_msg))
                except Exception as e:
                    await websocket.send(json.dumps({
                        'type': 'faceMatch',
                        'match': False,
                        'error': str(e)
                    }))
                continue

            # Direct camera request (from HUD UI button)
            if msg_type == 'cameraRequest':
                print("[bridge] cameraRequest received", flush=True)
                await websocket.send(json.dumps({"type": "cameraActive", "active": True}))
                frame_url = await asyncio.wait_for(capture_frame(), timeout=5.0)
                if frame_url:
                    await websocket.send(json.dumps({
                        "type": "cameraFrame",
                        "data": frame_url
                    }))
                await websocket.send(json.dumps({"type": "cameraActive", "active": False}))
                continue

            # All clients can send mic/command/chat (same as old bridge)
            if msg_type == 'mic':
                data_value = msg.get('data', '')
                if data_value and all(c in '0123456789abcdefABCDEF' for c in data_value[:50]):
                    audio_data = bytes.fromhex(data_value)
                else:
                    audio_data = base64.b64decode(data_value)

                if not audio_data:
                    await websocket.send(json.dumps({"type": "error", "data": "empty audio"}))
                    continue

                print(f"Received {len(audio_data)} bytes audio (raw)", flush=True)

                if len(audio_data) > 4 and audio_data[:4] == b'\x1a\x45\xdf\xa3':
                    print("Detected WebM format, converting to WAV...", flush=True)
                    audio_data = await convert_webm_to_wav(audio_data)
                    print(f"Converted to {len(audio_data)} bytes WAV", flush=True)

                text = await transcribe(audio_data)
                print(f"Transcribed: '{text}' (len={len(text)})", flush=True)

                if not text or text.startswith('error'):
                    await websocket.send(json.dumps({"type": "text", "data": text or "no speech"}))
                    continue

                # "Ask Ollie" trigger: deterministic escalation — checked before
                # the camera path (an explicit "ask ollie" wins), no 3B call.
                ask_stmt = _extract_ask_ollie(text)
                if ask_stmt is not None:
                    _log_interaction("ollie-ask", text, site="mic")
                    confirm = ASK_OLLIE_CONFIRM if ask_stmt else ASK_OLLIE_EMPTY
                    tts_audio = await synthesize(confirm)
                    if len(tts_audio) > 100:
                        audio_b64 = base64.b64encode(tts_audio).decode()
                        await websocket.send(json.dumps({
                            "type": "tts_audio",
                            "data": audio_b64,
                            "text": confirm
                        }))
                    else:
                        await websocket.send(json.dumps({"type": "text", "data": confirm}))
                    if ask_stmt:
                        reply = _cap_spoken(await ask_ollie(ask_stmt))
                        tts_audio = await synthesize(reply)
                        if len(tts_audio) > 100:
                            audio_b64 = base64.b64encode(tts_audio).decode()
                            await websocket.send(json.dumps({
                                "type": "tts_audio",
                                "data": audio_b64,
                                "text": reply
                            }))
                        else:
                            await websocket.send(json.dumps({"type": "text", "data": reply}))
                    continue

                # Camera-as-eyes path: if user asks what the model sees
                if _is_camera_request(text):
                    print(f"[bridge] camera request detected: '{text}'", flush=True)
                    await websocket.send(json.dumps({"type": "cameraActive", "active": True}))

                    frame_url = await asyncio.wait_for(capture_frame(), timeout=5.0)
                    if frame_url:
                        system_prompt = BODY_SYSTEM_PROMPT + (
                            " When the user asks you to describe what you see, "
                            "analyze the image they provide and describe the scene in 2-3 sentences. "
                            "Mention objects, people, animals, and spatial relationships."
                        )
                        payload = {
                            "model": "local",
                            "messages": [
                                {"role": "system", "content": system_prompt},
                                {
                                    "role": "user", "content": [
                                        {"type": "text", "text": text},
                                        {"type": "image_url", "image_url": {"url": frame_url}}
                                    ]
                                }
                            ],
                            "max_tokens": 256,
                            "temperature": 0.7,
                            "stream": False
                        }

                        try:
                            async with aiohttp.ClientSession(timeout=CAMERA_MODEL_TIMEOUT) as session:
                                async with session.post(BODY_MODEL_URL, json=payload) as resp:
                                    if resp.status == 200:
                                        result = await resp.json()
                                        reply = result['choices'][0]['message']['content']
                                    else:
                                        # Model doesn't support image_url — fall back to text with URL
                                        payload["messages"] = [
                                            {"role": "system", "content": system_prompt},
                                            {"role": "user", "content": f"{text}\n\n[Image URL: {frame_url[:200]}...]"}
                                        ]
                                        async with session.post(BODY_MODEL_URL, json=payload) as resp2:
                                            if resp2.status == 200:
                                                result = await resp2.json()
                                                reply = result['choices'][0]['message']['content']
                                            else:
                                                reply = "I can't describe what I see right now."
                        except Exception as e:
                            reply = f"Camera query error: {e}"
                    else:
                        reply = "Camera is not available right now."

                    tts_audio = await synthesize(reply)
                    if len(tts_audio) > 100:
                        audio_b64 = base64.b64encode(tts_audio).decode()
                        await websocket.send(json.dumps({
                            "type": "tts_audio",
                            "data": audio_b64,
                            "text": reply
                        }))
                    else:
                        await websocket.send(json.dumps({"type": "text", "data": reply}))

                    _log_interaction("model", text, site="mic-camera", reply=reply)
                    await websocket.send(json.dumps({"type": "cameraActive", "active": False}))
                    continue  # Don't fall through to normal mic handler

                # Phase B: deterministic intent layer — classify the user's words before the model.
                # A match fires the HUD command and speaks a fixed confirmation; no model call.
                intent = _classify_intent(text)
                if intent:
                    await websocket.send(json.dumps({
                        "type": "voiceCommand",
                        "data": {"command": intent},
                    }))
                    confirmation = INTENT_CONFIRMATIONS[intent]
                    tts_audio = await synthesize(confirmation)
                    if len(tts_audio) > 100:
                        audio_b64 = base64.b64encode(tts_audio).decode()
                        await websocket.send(json.dumps({
                            "type": "tts_audio",
                            "data": audio_b64,
                            "text": confirmation
                        }))
                    else:
                        await websocket.send(json.dumps({"type": "text", "data": confirmation}))
                    continue

                # Normal path — not a camera request, no intent match
                t0 = time.time()
                reply = await query_model(text)
                print(f"Model replied: '{reply}'", flush=True)
                if _is_escalation(reply):
                    print("[bridge] escalation detected — forwarding to Ollie", flush=True)
                    reply = _cap_spoken(await ask_ollie(text))
                _log_interaction("model", text, site="mic", reply=reply,
                                 elapsed_s=round(time.time() - t0, 1))

                tts_audio = await synthesize(reply)
                if len(tts_audio) > 100:
                    audio_b64 = base64.b64encode(tts_audio).decode()
                    await websocket.send(json.dumps({
                        "type": "tts_audio",
                        "data": audio_b64,
                        "text": reply
                    }))
                else:
                    await websocket.send(json.dumps({"type": "text", "data": reply}))

            elif msg_type == 'command':
                text = msg.get('data', '')
                print(f"Command: '{text}'", flush=True)

                # "Ask Ollie" trigger: deterministic escalation — checked before
                # the camera path (an explicit "ask ollie" wins), no 3B call.
                ask_stmt = _extract_ask_ollie(text)
                if ask_stmt is not None:
                    _log_interaction("ollie-ask", text, site="command")
                    confirm = ASK_OLLIE_CONFIRM if ask_stmt else ASK_OLLIE_EMPTY
                    tts_audio = await synthesize(confirm)
                    if len(tts_audio) > 100:
                        audio_b64 = base64.b64encode(tts_audio).decode()
                        await websocket.send(json.dumps({
                            "type": "tts_audio",
                            "data": audio_b64,
                            "text": confirm
                        }))
                    else:
                        await websocket.send(json.dumps({"type": "text", "data": confirm}))
                    if ask_stmt:
                        reply = _cap_spoken(await ask_ollie(ask_stmt))
                        tts_audio = await synthesize(reply)
                        if len(tts_audio) > 100:
                            audio_b64 = base64.b64encode(tts_audio).decode()
                            await websocket.send(json.dumps({
                                "type": "tts_audio",
                                "data": audio_b64,
                                "text": reply
                            }))
                        else:
                            await websocket.send(json.dumps({"type": "text", "data": reply}))
                    continue

                # Camera-as-eyes path: if user asks what the model sees
                if _is_camera_request(text):
                    print(f"[bridge] camera request detected: '{text}'", flush=True)
                    await websocket.send(json.dumps({"type": "cameraActive", "active": True}))

                    frame_url = await asyncio.wait_for(capture_frame(), timeout=5.0)
                    if frame_url:
                        system_prompt = BODY_SYSTEM_PROMPT + (
                            " When the user asks you to describe what you see, "
                            "analyze the image they provide and describe the scene in 2-3 sentences. "
                            "Mention objects, people, animals, and spatial relationships."
                        )
                        payload = {
                            "model": "local",
                            "messages": [
                                {"role": "system", "content": system_prompt},
                                {
                                    "role": "user", "content": [
                                        {"type": "text", "text": text},
                                        {"type": "image_url", "image_url": {"url": frame_url}}
                                    ]
                                }
                            ],
                            "max_tokens": 256,
                            "temperature": 0.7,
                            "stream": False
                        }

                        try:
                            async with aiohttp.ClientSession(timeout=CAMERA_MODEL_TIMEOUT) as session:
                                async with session.post(BODY_MODEL_URL, json=payload) as resp:
                                    if resp.status == 200:
                                        result = await resp.json()
                                        reply = result['choices'][0]['message']['content']
                                    else:
                                        # Model doesn't support image_url — fall back to text with URL
                                        payload["messages"] = [
                                            {"role": "system", "content": system_prompt},
                                            {"role": "user", "content": f"{text}\n\n[Image URL: {frame_url[:200]}...]"}
                                        ]
                                        async with session.post(BODY_MODEL_URL, json=payload) as resp2:
                                            if resp2.status == 200:
                                                result = await resp2.json()
                                                reply = result['choices'][0]['message']['content']
                                            else:
                                                reply = "I can't describe what I see right now."
                        except Exception as e:
                            reply = f"Camera query error: {e}"
                    else:
                        reply = "Camera is not available right now."

                    tts_audio = await synthesize(reply)
                    if len(tts_audio) > 100:
                        audio_b64 = base64.b64encode(tts_audio).decode()
                        await websocket.send(json.dumps({
                            "type": "tts_audio",
                            "data": audio_b64,
                            "text": reply
                        }))
                    else:
                        await websocket.send(json.dumps({"type": "text", "data": reply}))

                    _log_interaction("model", text, site="command-camera", reply=reply)
                    await websocket.send(json.dumps({"type": "cameraActive", "active": False}))
                    continue  # Don't fall through to normal command handler

                # Phase B: deterministic intent layer — same for typed commands
                intent = _classify_intent(text)
                if intent:
                    await websocket.send(json.dumps({
                        "type": "voiceCommand",
                        "data": {"command": intent},
                    }))
                    confirmation = INTENT_CONFIRMATIONS[intent]
                    tts_audio = await synthesize(confirmation)
                    if len(tts_audio) > 100:
                        audio_b64 = base64.b64encode(tts_audio).decode()
                        await websocket.send(json.dumps({
                            "type": "tts_audio",
                            "data": audio_b64,
                            "text": confirmation
                        }))
                    else:
                        await websocket.send(json.dumps({"type": "text", "data": confirmation}))
                    continue

                # Normal command path — not a camera request, no intent match
                t0 = time.time()
                reply = await query_model(text)
                print(f"Model replied: '{reply}'", flush=True)
                if _is_escalation(reply):
                    print("[bridge] escalation detected — forwarding to Ollie", flush=True)
                    reply = _cap_spoken(await ask_ollie(text))
                _log_interaction("model", text, site="command", reply=reply,
                                 elapsed_s=round(time.time() - t0, 1))

                tts_audio = await synthesize(reply)
                if len(tts_audio) > 100:
                    audio_b64 = base64.b64encode(tts_audio).decode()
                    await websocket.send(json.dumps({
                        "type": "tts_audio",
                        "data": audio_b64,
                        "text": reply
                    }))
                else:
                    await websocket.send(json.dumps({"type": "text", "data": reply}))

            elif msg_type == 'chat':
                text = msg.get('data', '')
                print(f"Chat: '{text}'", flush=True)

                # "Ask Ollie" trigger: deterministic escalation — checked before
                # the camera path (an explicit "ask ollie" wins), no 3B call.
                ask_stmt = _extract_ask_ollie(text)
                if ask_stmt is not None:
                    _log_interaction("ollie-ask", text, site="chat")
                    confirm = ASK_OLLIE_CONFIRM if ask_stmt else ASK_OLLIE_EMPTY
                    await websocket.send(json.dumps({
                        "type": "chat_reply",
                        "data": confirm,
                        "text": confirm
                    }))
                    tts_audio = await synthesize(confirm)
                    if len(tts_audio) > 100:
                        audio_b64 = base64.b64encode(tts_audio).decode()
                        await websocket.send(json.dumps({
                            "type": "tts_audio",
                            "data": audio_b64,
                            "text": confirm
                        }))
                    else:
                        await websocket.send(json.dumps({"type": "text", "data": confirm}))
                    if ask_stmt:
                        reply = await ask_ollie(ask_stmt)
                        await websocket.send(json.dumps({
                            "type": "chat_reply",
                            "data": reply,
                            "text": reply
                        }))
                        await websocket.send(json.dumps({
                            "type": "sentiment",
                            "data": _analyze_sentiment(reply),
                        }))
                    continue

                # Camera-as-eyes path: if user asks what the model sees
                if _is_camera_request(text):
                    print(f"[bridge] camera request detected: '{text}'", flush=True)
                    await websocket.send(json.dumps({"type": "cameraActive", "active": True}))

                    frame_url = await asyncio.wait_for(capture_frame(), timeout=5.0)
                    if frame_url:
                        system_prompt = BODY_SYSTEM_PROMPT + (
                            " When the user asks you to describe what you see, "
                            "analyze the image they provide and describe the scene in 2-3 sentences. "
                            "Mention objects, people, animals, and spatial relationships."
                        )
                        payload = {
                            "model": "local",
                            "messages": [
                                {"role": "system", "content": system_prompt},
                                {
                                    "role": "user", "content": [
                                        {"type": "text", "text": text},
                                        {"type": "image_url", "image_url": {"url": frame_url}}
                                    ]
                                }
                            ],
                            "max_tokens": 256,
                            "temperature": 0.7,
                            "stream": False
                        }

                        try:
                            async with aiohttp.ClientSession(timeout=CAMERA_MODEL_TIMEOUT) as session:
                                async with session.post(BODY_MODEL_URL, json=payload) as resp:
                                    if resp.status == 200:
                                        result = await resp.json()
                                        reply = result['choices'][0]['message']['content']
                                    else:
                                        payload["messages"] = [
                                            {"role": "system", "content": system_prompt},
                                            {"role": "user", "content": f"{text}\n\n[Image URL: {frame_url[:200]}...]"}
                                        ]
                                        async with session.post(BODY_MODEL_URL, json=payload) as resp2:
                                            if resp2.status == 200:
                                                result = await resp2.json()
                                                reply = result['choices'][0]['message']['content']
                                            else:
                                                reply = "I can't describe what I see right now."
                        except Exception as e:
                            reply = f"Camera query error: {e}"
                    else:
                        reply = "Camera is not available right now."

                    await websocket.send(json.dumps({
                        "type": "chat_reply",
                        "data": reply,
                        "text": reply
                    }))
                    # Sentiment analysis for chat replies
                    sentiment = _analyze_sentiment(reply)
                    await websocket.send(json.dumps({
                        "type": "sentiment",
                        "data": sentiment,
                    }))
                    _log_interaction("model", text, site="chat-camera", reply=reply)
                    await websocket.send(json.dumps({"type": "cameraActive", "active": False}))
                    continue

                # Phase B: deterministic intent layer — same for typed commands
                intent = _classify_intent(text)
                if intent:
                    await websocket.send(json.dumps({
                        "type": "voiceCommand",
                        "data": {"command": intent},
                    }))
                    confirmation = INTENT_CONFIRMATIONS[intent]
                    await websocket.send(json.dumps({
                        "type": "chat_reply",
                        "data": confirmation,
                        "text": confirmation
                    }))
                    tts_audio = await synthesize(confirmation)
                    if len(tts_audio) > 100:
                        audio_b64 = base64.b64encode(tts_audio).decode()
                        await websocket.send(json.dumps({
                            "type": "tts_audio",
                            "data": audio_b64,
                            "text": confirmation
                        }))
                    else:
                        await websocket.send(json.dumps({"type": "text", "data": confirmation}))
                    continue

                t0 = time.time()
                reply = await query_model(text)
                print(f"Model replied: '{reply}'", flush=True)
                if _is_escalation(reply):
                    print("[bridge] escalation detected — forwarding to Ollie", flush=True)
                    reply = await ask_ollie(text)
                _log_interaction("model", text, site="chat", reply=reply,
                                 elapsed_s=round(time.time() - t0, 1))

                await websocket.send(json.dumps({
                    "type": "chat_reply",
                    "data": reply,
                    "text": reply
                }))
                # Sentiment analysis for chat replies
                sentiment = _analyze_sentiment(reply)
                await websocket.send(json.dumps({
                    "type": "sentiment",
                    "data": sentiment,
                }))

            else:
                await websocket.send(json.dumps({"type": "error", "data": f"unknown type: {msg_type}"}))

    except websockets.exceptions.ConnectionClosed:
        pass
    except Exception as e:
        print(f"Error: {e}", flush=True)
    finally:
        if websocket in hud_clients:
            hud_clients.discard(websocket)
            print(f"HUD client disconnected ({len(hud_clients)} remaining)", flush=True)
        print(f"Client disconnected: {websocket.remote_address}", flush=True)


async def main():
    """Start the voice bridge server."""
    print(f"Voice bridge starting on port {PORT}", flush=True)
    
    forwarder = asyncio.create_task(event_forwarder())
    detector_poll = asyncio.create_task(detector_poller())
    
    async with websockets.serve(handle_client, "0.0.0.0", PORT):
        print(f"Voice bridge running on ws://0.0.0.0:{PORT}", flush=True)
        await asyncio.Future()
    
    forwarder.cancel()
    detector_poll.cancel()


if __name__ == '__main__':
    asyncio.run(main())
