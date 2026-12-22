# HOUND

![HOUND boot screen — arcade attract mode, loading bar running](public/images/readme-hero.png)

A local-first, two-machine AI assistant system. **HOUND** is the infrastructure; **Otto** is the voice assistant that lives on it. No cloud dependencies, no per-token billing, no conversation leaves the house.

Everything runs on hardware I own: a 4-core, CPU-only mini-PC facing the TV, and a build/inference machine with three Tesla V100s. The constraints are the design.

> **Status:** 15+ features deployed and verified on the living-room TV. Actively developed.

> **About this repo:** a curated public snapshot. The full development history — 238 commits since October 2026 — lives in the private working repo; this repo carries the source, docs, and demo.

**Demo:** full walk-through — wake word → voice query → HUD response → escalation to the main AI. **[Watch on YouTube](https://youtu.be/affCPA8estw)** — streams in-browser, no download; raw files also on this repo's [GitHub Releases](https://github.com/SamBo-2286/Hound/releases) page.

## What it does

- **Wake word** — a custom-trained MFCC + LSTM classifier (~56K params, ONNX) runs on the CPU-only box. Say "HOUND," the TV wakes.
- **Voice assistant** — Whisper STT on-body, deterministic intent layer, then a fast lane (a 3B vision-language model on the body, ~0.6 tok/s on CPU — honest number, tight budget) or an escalation lane to the main AI for anything the fast lane shouldn't handle. TTS speaks the answer.
- **Camera as eyes** — C920 → ffmpeg → MJPEG → YOLOv8n motion detection and face-verified unlock.
- **TV HUD** — a Next.js kiosk: lock screen with lock-FSM, avatar states, chat, settings, motion alerts. All state flows through one stable-reference hook.
- **Memory loop** — interactions are logged append-only on the body; a weekly extraction job distills them into the assistant's living guide and a compact system prompt. The assistant gets to know the house without a cloud service.
- **Escalation** — hard or ambiguous questions route over the LAN to the brain, where the main AI answers and the reply is spoken back on the TV.

## Debugging stories (short version)

- **58,000 WebSocket reconnects in 30 minutes** — one unstable render reference made every effect tear down and rebuild per render. One stable object fixed it; the commit became a load-bearing rule.
- **2s → 78s reply death spiral** — five leaked ffmpeg encoders pinned a 4-core box at load 5.8. Every subprocess now ships with a reap path.
- **Wake word: 0.97 in validation, 0.01 in production** — training clips came from a different mic, distance, and room. Now every clip is recorded on the deployment hardware.

Full write-ups in the [case study](docs/case-study-hound.md); the running incident log is [DECISIONS.md](docs/DECISIONS.md).

## Hardware

| | Role | Specs |
|---|---|---|
| **Brain** | builds, serves inference, memory | Ryzen 5 5500 (6C/12T), 46 GB DDR4, 3× Tesla V100-SXM2 16 GB + GTX 1080, Ubuntu 24.04 |
| **Body** | everything facing the TV | Intel i5-7400 (4C, CPU-only), Debian, Chromium kiosk, 9 systemd services |

The body runs a hard load-average budget (< 1.5) — every polling or inference loop on it has a cadence cap and a pause condition. The brain serves 17 registered models through llama-swap (Qwen3/3.5/3.6/3.8/4 families, Qwen3-VL, Gemma 4, gpt-oss-20b, Qwen2.5 coder/VL) The Hindsight memory store runs in Docker on embedded Postgres — no cloud service in the loop.

## Architecture

```
BODY — CPU-only box, load budget < 1.5

  C920 camera → ffmpeg MJPEG (:8084)
                 ├→ YOLOv8n detector (:18765) → motion alerts
                 └→ HUD camera-as-eyes views

  Mic → Whisper STT (:8090) ┐
  Wake word (ONNX, CPU) ────┴→ voice bridge (:8092)
                               ├→ Next.js HUD (:3000) → Chromium kiosk → TV
                               └→ intent layer
                                    ├─ fast lane: 3B VLM on body (:8093, CPU)
                                    └─ escalation: HTTP over LAN → brain gateway → main AI
                                         (brain: 3× V100, llama-swap, 17 registered models)

  Both lanes → TTS (:8091) → speakers
```

See [ARCHITECTURE.md](ARCHITECTURE.md) for the full design: pipelines, state machines, deploy gate, and the design constraints that shaped everything.

## Repository layout

```
app/ components/ lib/     Next.js HUD (React 19, stable-reference state hook)
public/                   fonts + HUD art
voice-bridge.py           body-side voice pipeline + intent layer + escalation
otto-prompt.txt           the compact system prompt distilled by the memory loop
scripts/                  MJPEG detector server, face verification, systemd unit
bin/                      motion alert helper
wake-word/                trainers, runtime detector (v2), trained ONNX model, archive/
bridge/                   brain-side gateway (escalation target)
deploy/                   the deploy gate (build → ship → wipe → verify)
ARCHITECTURE.md           the full design doc
docs/                     decision log; case study; journey; memory migration; EXCLUDED manifest
```

## Deploy gate

Nothing reaches the TV without passing the gate: build → full tar → body wipe → extract → restart → wire-verify. Exit 0 means deployed. Three verification labels are used throughout this project's history:

1. **deployed** — gate exited 0
2. **wire-verified** — endpoints checked programmatically
3. **TV-verified** — checked on the actual display, by a human, in the living room

Only the third one counts as done.

## How this was built

Built with AI coding assistance — agent-driven development under human review. I set the design and constraints, ran the hardware (both machines, GPUs, camera, mic, TV), and verified every feature on the actual display myself before it counted as shipped. The AI wrote code; the design calls, the incidents, and the rules in DECISIONS.md are mine. Happy to walk through any part of it.

## Known limitations

- **Trusted-network only.** Services bind to 0.0.0.0 on the home LAN (ufw default-deny, Tailscale for remote access) — built for one trusted household, not the internet. Single owner; no multi-user auth.
- **Personal project, not a product.** All-rights-reserved; built for my house. No support guarantees, no packaging, no multi-platform testing.
- **Numbers are hardware-specific.** The fast lane's ~0.6 tok/s and the <1.5 load budget describe an i5-7400 CPU-only body; the 70–110 tok/s escalation lane describes 3× V100-SXM2 without NVLink. Neither generalizes to other hardware.
- **One voice, one keyword, one room.** The wake word is tuned to my voice and my living-room acoustics by design — not a general detector.

## What's not in this repo

Training audio, face references, interaction logs, credentials, and personal vault data are excluded by design — see [EXCLUDED.md](docs/EXCLUDED.md) for the full manifest and why.

## Related writing

- [Case study](docs/case-study-hound.md): the full build story, incidents, and lessons
- [Journey](docs/the-journey.md): from old hardware and retired RPC clusters to this system
- [Memory migration](docs/memory-migration.md): the build-vs-switch decision (Honcho → Hindsight)

## Contact

- **Email:** samgross1813@gmail.com
- **GitHub:** [github.com/SamBo-2286](https://github.com/SamBo-2286)

Questions, opportunities, or code review welcome — the demo video above shows the system running end to end.
