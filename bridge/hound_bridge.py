#!/usr/bin/env python3
"""
HOUND BRIDGE — PC1 (brain) side daemon.
Serves the body (10.0.0.2) the data the main HUD needs:

  GET /api/stats       -> {cpu, ram, gpu, temp, load, model, gpus:[...]}
  GET /api/vault-graph -> {nodes:[{id,name}], links:[{s,t}], count, ts}
  GET /health          -> {ok, uptime_s}

Design notes:
  - CPU: /proc/stat delta (1s sample kept by background thread). Independent of llama-swap.
  - RAM: /proc/meminfo (MemAvailable).
  - GPU: nvidia-smi (3s cache). "Active" GPU = most VRAM used (the loaded model's
    card); if no card holds >512MB (nothing resident), gpu/temp = average of all cards.
  - model: llama-swap /v1/models (5s cache) — first model with status loaded.
  - vault-graph: direct filesystem scan of the vault (no Obsidian REST needed),
    60s cache. Links = [[wikilinks]], self-links and dangling targets dropped.
  - ThreadingHTTPServer so a hung client can't block others.
"""
import hashlib
import json
import math
import os
import random
import re
import subprocess
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HOST = "0.0.0.0"
PORT = 8090
LLAMA_SWAP = "http://127.0.0.1:8080/v1/models"
VAULT = os.environ.get("HOUND_VAULT", os.path.expanduser("~/obsidian-vault"))
MAX_NODES = 600
GRAPH_CACHE_TTL = 60
SMI_CACHE_TTL = 3
MODEL_CACHE_TTL = 5
ACTIVE_GPU_MIN_MEM_MB = 512  # below this, nothing counts as "the model's card"
GRAPH_JSON_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "graph.json")
LAYOUT_SEED = 42

# ── Escalation (Phase C: Ollie link) ──
# POST /api/escalate runs the user's question through the real ollie profile one-shot.
# One escalation at a time (_escalate_lock); hard 180s cap.
HERMES_BIN = os.environ.get("HERMES_BIN", os.path.expanduser("~/.local/bin/hermes"))
OLLIE_HOME = os.environ.get("HERMES_PROFILE", os.path.expanduser("~/.hermes/profiles/ollie"))
ESCALATE_TIMEOUT = 180
ESCALATE_MAX_QUESTION = 2000
ESCALATE_WRAP = (
    "Otto, the home voice assistant on the body computer, has escalated the user's question to you. "
    "The user said: \"{q}\". Answer the user. Your answer will be read aloud by text-to-speech: "
    "3 to 4 short plain sentences, no markdown, no code blocks, no lists. "
    "If the real work needs more than a quick action, say in those sentences what you did or will do."
)
_escalate_lock = threading.Lock()

# Wikilink pattern: [[target]] or [[target|alias]] or [[target#anchor]]
_wiki_re = re.compile(r"\[\[([^\]|#]+)(?:#[^\]|]+)?(?:\|[^\]]+)?\]\]")

START = time.time()
_lock = threading.Lock()


def _strip_markdown(text: str) -> str:
    """Strip common markdown from a single line of text."""
    # Remove leading # headings
    s = text.lstrip("#").lstrip()
    # Remove wikilinks [[target|alias]] -> alias or target
    s = _wiki_re.sub(lambda m: m.group(1).split("|")[-1].strip(), s)
    # Remove wikilinks with anchors [[file#section]] -> file
    # (already handled by the pattern above — it captures the part before #)
    # Remove inline links [text](url) -> text
    s = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", s)
    # Remove emphasis markers
    s = s.strip("*_~`>")
    # Trailing markers
    s = s.rstrip("*_~`>")
    return s.strip()


def _first_line(text: str) -> str:
    """Extract first non-frontmatter line, strip markdown, truncate at 80 chars."""
    lines = text.split("\n")
    # Skip YAML frontmatter (leading --- block)
    i = 0
    if lines and lines[0].strip() == "---":
        for j in range(1, len(lines)):
            if lines[j].strip() == "---":
                i = j + 1
                break
        else:
            return ""
    # Find first non-empty line
    for j in range(i, len(lines)):
        stripped = lines[j].strip()
        if stripped:
            return _strip_markdown(stripped)[:80] + ("\u2026" if len(stripped) > 80 else "")
    return ""


def _compute_layout(node_ids, link_pairs):
    """Deterministic force-directed layout. Returns dict of id -> {x, y, r}."""
    rng = random.Random(LAYOUT_SEED)
    linked_ids = set()
    for s, t in link_pairs:
        linked_ids.add(s)
        linked_ids.add(t)

    linked = [nid for nid in node_ids if nid in linked_ids]
    orphans = sorted([nid for nid in node_ids if nid not in linked_ids], key=str.lower)

    # Init positions on a small circle around center
    cx, cy = 500, 500
    init_r = 50
    positions = {}
    for i, nid in enumerate(linked):
        a = (i / max(1, len(linked))) * 2 * math.pi + rng.uniform(-0.1, 0.1)
        positions[nid] = {
            "x": cx + math.cos(a) * init_r + rng.uniform(-5, 5),
            "y": cy + math.sin(a) * init_r + rng.uniform(-5, 5),
        }

    # Build adjacency for link count
    adj = {nid: set() for nid in node_ids}
    for s, t in link_pairs:
        if s in adj:
            adj[s].add(t)
        if t in adj:
            adj[t].add(s)

    # Force-directed simulation: 300 iterations
    for iteration in range(300):
        # Repulsion between all linked pairs
        for i in range(len(linked)):
            for j in range(i + 1, len(linked)):
                a, b = linked[i], linked[j]
                dx = positions[a]["x"] - positions[b]["x"]
                dy = positions[a]["y"] - positions[b]["y"]
                dist2 = dx * dx + dy * dy
                if dist2 < 1:
                    dist2 = 1
                dist = math.sqrt(dist2)
                force = 800 / dist2
                fx = (dx / dist) * force
                fy = (dy / dist) * force
                positions[a]["x"] += fx * 0.1
                positions[a]["y"] += fy * 0.1
                positions[b]["x"] -= fx * 0.1
                positions[b]["y"] -= fy * 0.1

        # Link springs
        for s, t in link_pairs:
            if s not in positions or t not in positions:
                continue
            a, b = positions[s], positions[t]
            dx = b["x"] - a["x"]
            dy = b["y"] - a["y"]
            dist = math.sqrt(dx * dx + dy * dy) or 1
            spring_len = 40
            force = (dist - spring_len) * 0.01
            fx = (dx / dist) * force
            fy = (dy / dist) * force
            a["x"] += fx * 0.1
            a["y"] += fy * 0.1
            b["x"] -= fx * 0.1
            b["y"] -= fy * 0.1

        # Center gravity
        for nid in linked:
            p = positions[nid]
            p["x"] += (cx - p["x"]) * 0.005
            p["y"] += (cy - p["y"]) * 0.005

        # Clamp to 1000x1000 box
        for nid in linked:
            p = positions[nid]
            p["x"] = max(10, min(990, p["x"]))
            p["y"] = max(10, min(990, p["y"]))

    # Compute blob radius: max dist from centroid to any linked node
    if linked:
        blob_cx = sum(positions[nid]["x"] for nid in linked) / len(linked)
        blob_cy = sum(positions[nid]["y"] for nid in linked) / len(linked)
        R = max(
            math.sqrt((positions[nid]["x"] - blob_cx) ** 2 + (positions[nid]["y"] - blob_cy) ** 2)
            for nid in linked
        ) or 100
    else:
        R = 100
        blob_cx, blob_cy = cx, cy

    # Place orphans on a circle of radius 1.15 × R
    for i, nid in enumerate(orphans):
        angle = -math.pi / 2 + (i / max(1, len(orphans))) * 2 * math.pi
        jitter = 1 + rng.uniform(-0.03, 0.03)  # ±3%
        radius = 1.15 * R * jitter
        positions[nid] = {
            "x": blob_cx + math.cos(angle) * radius,
            "y": blob_cy + math.sin(angle) * radius,
        }

    # Compute node radii
    for nid in node_ids:
        lc = len(adj.get(nid, set()))
        if nid not in linked_ids:
            positions[nid]["r"] = 2
        else:
            positions[nid]["r"] = min(9, 2 + 1.2 * math.sqrt(lc))

    return positions


def _build_raw_vault():
    """Like _scan_vault but also captures first_line per node."""
    raw_nodes = {}  # id -> {name, first_line}
    link_set = set()
    for root, _dirs, files in os.walk(VAULT):
        if ".obsidian" in root.split("/"):
            continue
        for fn in files:
            if not fn.endswith(".md"):
                continue
            name = fn[:-3]
            try:
                with open(f"{root}/{fn}", encoding="utf-8", errors="ignore") as f:
                    text = f.read()
            except OSError:
                continue
            raw_nodes[name] = {"name": name, "first_line": _first_line(text)}
            for target in _wiki_re.findall(text):
                target = target.strip()
                if target.endswith(".md"):
                    target = target[:-3]
                target = target.rsplit("/", 1)[-1]  # Obsidian path form (folder/name) → basename
                if target and target != name:
                    link_set.add((name, target))

    names = sorted(raw_nodes.keys(), key=str.lower)
    if len(names) > MAX_NODES:
        names = names[:MAX_NODES]
    keep = set(names)
    out_links = [{"s": s, "t": t} for (s, t) in link_set if s in keep and t in keep]

    # Compute link_count per node
    adj = {n: set() for n in names}
    raw_links = [(l["s"], l["t"]) for l in out_links]
    for s, t in raw_links:
        adj[s].add(t)
        adj[t].add(s)

    # Compute layout
    try:
        t0 = time.time()
        positions = _compute_layout(names, raw_links)
        elapsed_ms = round((time.time() - t0) * 1000)
        print(f"layout computed: {elapsed_ms}ms for {len(names)} nodes", flush=True)
    except Exception as e:
        print(f"layout computation failed: {e}", flush=True)
        return None

    # Build graph.json payload
    node_ids_sorted = sorted(names)
    layout_hash = hashlib.sha256(
        json.dumps({"ids": node_ids_sorted, "links": sorted([(l["s"], l["t"]) for l in out_links])}).encode()
    ).hexdigest()

    graph_nodes = []
    for n in names:
        lc = len(adj.get(n, set()))
        pos = positions.get(n, {"x": 0, "y": 0, "r": 2})
        graph_nodes.append({
            "id": n,
            "name": n,
            "first_line": raw_nodes[n]["first_line"],
            "link_count": lc,
            "x": round(pos["x"], 2),
            "y": round(pos["y"], 2),
            "r": round(pos["r"], 2),
        })

    return {
        "layout_hash": layout_hash,
        "ts": round(time.time()),
        "count": len(names),
        "nodes": graph_nodes,
        "links": out_links,
    }


_graph_layout_cache = {"t": 0, "payload": None}


def build_graph():
    now = time.time()
    if now - _graph_layout_cache["t"] > GRAPH_CACHE_TTL or _graph_layout_cache["payload"] is None:
        try:
            result = _build_raw_vault()
            if result is None:
                # Layout failed — keep serving last-good payload, don't overwrite with bare scan
                if _graph_layout_cache["payload"] is None:
                    _graph_layout_cache["payload"] = {
                        "nodes": [], "links": [], "count": 0,
                        "ts": round(time.time()), "error": "layout failed"
                    }
            else:
                # Check if layout changed
                cached_hash = _graph_layout_cache["payload"].get("layout_hash") if _graph_layout_cache["payload"] else None
                if cached_hash != result["layout_hash"]:
                    # Write graph.json to disk
                    try:
                        with open(GRAPH_JSON_PATH, "w") as f:
                            json.dump(result, f)
                    except Exception:
                        pass  # disk full, etc. — don't block
                    _graph_layout_cache.update(t=now, payload=result)
                # else: same vault content, keep existing payload
        except Exception as e:
            if _graph_layout_cache["payload"] is None:
                _graph_layout_cache["payload"] = {"nodes": [], "links": [], "count": 0,
                                                   "ts": round(time.time()), "error": str(e)}
    return _graph_layout_cache["payload"]

# ---------------------------------------------------------------- /proc/stat
_cpu_prev: tuple[int, int] | None = None
_cpu_lock = threading.Lock()

def _cpu_sample():
    with open("/proc/stat") as f:
        parts = f.readline().split()
    vals = list(map(int, parts[1:]))
    idle = vals[3] + vals[4]  # idle + iowait
    total = sum(vals)
    return total, idle

def _cpu_tick():
    global _cpu_prev
    while True:
        time.sleep(1)
        try:
            with _cpu_lock:
                _cpu_prev = _cpu_sample()
        except Exception:
            pass

# ---------------------------------------------------------------- helpers
def _meminfo():
    info = {}
    with open("/proc/meminfo") as f:
        for line in f:
            k, v = line.split(":", 1)
            info[k] = int(v.strip().split()[0])  # kB
    total = info["MemTotal"]
    avail = info["MemAvailable"]
    return round(100.0 * (total - avail) / total, 1)

def _loadavg():
    with open("/proc/loadavg") as f:
        return float(f.read().split()[0])

def _nvidia():
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,name,memory.used,memory.total,"
         "utilization.gpu,temperature.gpu", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, timeout=10).stdout
    gpus = []
    for line in out.strip().splitlines():
        i, name, mu, mt, util, temp = [x.strip() for x in line.split(",")]
        gpus.append({"i": int(i), "name": name,
                     "mem_mb": int(mu), "mem_total_mb": int(mt),
                     "util": int(util), "temp": int(temp)})
    return gpus

_smi_cache = {"t": 0, "gpus": []}
def _gpus():
    now = time.time()
    if now - _smi_cache["t"] > SMI_CACHE_TTL or not _smi_cache["gpus"]:
        try:
            _smi_cache.update(t=now, gpus=_nvidia())
        except Exception:
            pass  # keep last known
    return _smi_cache["gpus"]

_model_cache = {"t": 0, "model": None}
def _loaded_model():
    now = time.time()
    if now - _model_cache["t"] > MODEL_CACHE_TTL:
        model = None
        try:
            with urllib.request.urlopen(LLAMA_SWAP, timeout=3) as r:
                data = json.load(r)
            for m in data.get("data", []):
                if m.get("status", {}).get("value") == "loaded":
                    model = m["id"]
                    break
        except Exception:
            pass
        _model_cache.update(t=now, model=model)
    return _model_cache["model"]

# ---------------------------------------------------------------- stats
def build_stats():
    # CPU from 1s delta
    cpu = 0.0
    with _cpu_lock:
        cur_total, cur_idle = _cpu_sample()
        if _cpu_prev:
            dt = cur_total - _cpu_prev[0]
            di = cur_idle - _cpu_prev[1]
            if dt > 0:
                cpu = max(0.0, min(100.0, 100.0 * (1 - di / dt)))
    gpus = _gpus()
    if gpus:
        active = max(gpus, key=lambda g: g["mem_mb"])
        if active["mem_mb"] >= ACTIVE_GPU_MIN_MEM_MB:
            gpu, temp = active["util"], active["temp"]
        else:
            gpu = round(sum(g["util"] for g in gpus) / len(gpus))
            temp = round(sum(g["temp"] for g in gpus) / len(gpus))
    else:
        gpu, temp = 0, 0
    return {
        "cpu": round(cpu, 1),
        "ram": _meminfo(),
        "gpu": gpu,
        "temp": temp,
        "load": _loadavg(),
        "model": _loaded_model(),
        "gpus": gpus,
        "ts": round(time.time()),
    }

# ---------------------------------------------------------------- escalation (Phase C)
def _parse_ollie_output(stdout: str) -> str:
    """Drop the trailing session_id line(s); return the agent's final answer text."""
    lines = [ln for ln in stdout.splitlines() if not ln.startswith("session_id:")]
    return "\n".join(lines).strip()


def _run_ollie(question: str):
    """Run the question through the ollie profile one-shot. Returns (answer, elapsed_s).

    Raises subprocess.TimeoutExpired on the hard 180s cap.
    """
    wrapped = ESCALATE_WRAP.format(q=question)
    env = dict(os.environ, HERMES_HOME=OLLIE_HOME)
    t0 = time.time()
    proc = subprocess.run(
        [HERMES_BIN, "chat", "-Q", "-q", wrapped],
        capture_output=True, text=True, timeout=ESCALATE_TIMEOUT, env=env,
    )
    return _parse_ollie_output(proc.stdout), round(time.time() - t0, 1)


# ---------------------------------------------------------------- http
class Handler(BaseHTTPRequestHandler):
    def _send(self, obj, code=200):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = self.path.split("?")[0]
        try:
            if path == "/api/stats":
                self._send(build_stats())
            elif path == "/api/vault-graph":
                self._send(build_graph())
            elif path == "/health":
                self._send({"ok": True, "uptime_s": round(time.time() - START)})
            else:
                self._send({"error": "not found"}, 404)
        except Exception as e:
            self._send({"error": str(e)}, 500)

    def do_POST(self):
        path = self.path.split("?")[0]
        if path != "/api/escalate":
            self._send({"error": "not found"}, 404)
            return
        try:
            length = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(length) if length > 0 else b""
            try:
                payload = json.loads(raw.decode("utf-8", errors="replace"))
            except Exception:
                self._send({"error": "bad json"}, 400)
                return
            question = payload.get("question") if isinstance(payload, dict) else None
            if (not isinstance(question, str)) or (not question.strip()) \
                    or len(question) > ESCALATE_MAX_QUESTION:
                self._send({"error": "bad question"}, 400)
                return
            if not _escalate_lock.acquire(blocking=False):
                self._send({"error": "busy"}, 409)
                return
            try:
                try:
                    answer, elapsed = _run_ollie(question.strip())
                except subprocess.TimeoutExpired:
                    self._send({"error": "agent timeout"}, 504)
                    return
            finally:
                _escalate_lock.release()
            if answer:
                self._send({"answer": answer, "elapsed_s": elapsed})
            else:
                self._send({"error": "empty answer"}, 500)
        except Exception as e:
            self._send({"error": str(e)}, 500)

    def log_message(self, format, *args):
        pass  # quiet

def main():
    threading.Thread(target=_cpu_tick, daemon=True).start()
    srv = ThreadingHTTPServer((HOST, PORT), Handler)
    print(f"hound-bridge listening on {HOST}:{PORT} (vault={VAULT})", flush=True)
    srv.serve_forever()

if __name__ == "__main__":
    main()
