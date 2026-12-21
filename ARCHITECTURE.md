# HOUND Architecture

Companion to [README.md](README.md). This document describes how the system is put together and, more importantly, *why* — the constraints and incidents that shaped each decision are recorded in [docs/DECISIONS.md](docs/DECISIONS.md).

## The two-machine split

The system runs on two physical machines on a home LAN:

- **Brain** — the build and inference machine. Serves 17 registered models via llama-swap across three V100s, hosts Qdrant + Hindsight (memory) in Docker, builds the HUD, and runs the deploy gate.
- **Body** — the interaction machine. A 4-core, CPU-only box connected to the TV: camera, mic, speakers, Chromium kiosk, and nine systemd services.

The split exists because of a lesson from a retired predecessor: an earlier two-PC setup used ggml RPC to split model inference across machines. It worked, but it was brittle — boot-order coupling, protocol version mismatches between the two ends, and latency that made it unusable for interactive work. HOUND's split is different: the body runs *nothing* that depends on the brain being up for basic operation. The brain is an enhancement (escalation lane), not a dependency. When the brain is down, the body still wakes, still answers simple intents, still shows the HUD.

## Voice pipeline

```
mic → Whisper STT (:8090) → voice bridge (WS :8092) → intent layer
                                                        ├─ fast lane: 3B VLM on body (:8093, CPU)
                                                        └─ escalation: HTTP → brain gateway → main AI
both lanes → TTS (:8091) → speakers
```

Design rules for this pipeline:

- **Deterministic intent layer first.** A trigger table of known commands is matched before any model runs. Most interactions never touch an LLM. This is the main CPU-budget saver on a 4-core box.
- **Two lanes, one budget.** The fast lane (body 3B model) runs at ~0.6 tok/s on CPU — disclosed honestly; it answers short, simple things while the box stays under its load-average budget. Anything hard, ambiguous, or requiring real reasoning escalates to the brain, where the main AI has the V100s. The escalation contract is a single spoken phrase ("I will ask the main AI.") so the user always knows a round-trip is happening.
- **No secrets, no audio leaves the body.** The bridge forwards text only.
- **Append-only interaction log.** Every utterance, intent match, and escalation is logged to `interactions.jsonl` on the body (runtime file, never committed) — the raw material for the memory loop.

## Wake word

Custom pipeline, trained on the V100s, inferred on the body's CPU:

```
audio chunks → energy VAD → librosa MFCC (13 coeffs, 80 frames) → LSTM (2 layers, 64 hidden) → FC(32) → binary
```

~56K parameters, exported to ONNX (227 KB) so the body needs no ML framework. Commercial options (Porcupine) were evaluated and rejected: cloud account dependency conflicts with the local-first constraint.

**The hard lesson:** the first trained model validated at 0.97 on a held-out set and scored 0.01 in production — the training environment and the deployment environment saw different audio. Metrics from a lab split mean nothing here. The model is judged by TV tests: does it wake when the user says "HOUND," and does it stay quiet otherwise. The threshold was tuned against real living-room audio (TV noise, reverb, distance), not against a validation curve.

## Vision pipeline

```
C920 → ffmpeg → MJPEG (:8084, secondary :8085)
                 ├→ YOLOv8n detector (:18765) → motion alerts
                 └→ HUD (camera-as-eyes views)
```

Face verification (`scripts/face-verify.py`) gates unlock: reference encodings live in a runtime directory on the body, never in the repo. The detector runs at a capped cadence with a pause condition — on a CPU-only box, an uncapped inference loop is how the load budget dies.

## HUD (Next.js)

React 19 / Next.js 16 kiosk app. Non-obvious invariants:

- **`useHudState()` returns a stable object.** The hook is the single state surface; returning fresh object identities every render caused re-render storms in early builds. Everything that consumes HUD state depends on reference stability.
- **Lock FSM.** `UNLOCKED → WAITING → SCANNING → PASSWORD` with explicit transitions (`lib/lock-fsm.ts`). Wake word enters SCANNING when face unlock is enabled, PASSWORD otherwise. Face match can drop to PASSWORD (fallback), never skip it.
- **Edge-triggered everything.** Alerts, state changes, and UI reactions fire on transitions, not on levels. A motion alert that re-fires every frame is a bug, not a feature.
- **One state source.** No component-local mirrors of server state; the kiosk renders from the hook.

## Memory loop

The assistant's "personality grows" mechanism, fully local:

1. `interactions.jsonl` accumulates on the body (append-only, cheap).
2. A weekly cron job (Sunday 3:30 AM) runs an extraction pass over new interactions.
3. Extraction updates `OTTO-GUIDE.md` — a living document of what the assistant has learned about the house, its rules, and its preferences.
4. A compact system prompt (`otto-prompt.txt`) is distilled from the guide and shipped with each deploy.

The guide is the only file the extraction job is allowed to write. Write-once prompts rot; a living guide with a controlled writer doesn't.

## Deploy gate

`deploy/deploy.sh` is the only path to the TV:

```
build HUD → tar full bundle → SSH to body → wipe → extract → restart services → wire-verify endpoints
```

Exit 0 = deployed. The gate enforces: full-tar (no partial deploys), wire-verify (endpoints answer before it claims success), and an `--expect` string check so a deploy of the wrong build fails loudly. Brain-side gateway changes deploy first (the body calls the gateway), with a smoke test before the body gate runs.

Three labels track truth: **deployed** (gate exit 0), **wire-verified** (endpoints checked), **TV-verified** (a human looked at the display). Only TV-verified counts as done — which is why the gate was built to be boring and repeatable.

## Design constraints (the rules that shaped the code)

- Body load average stays under 1.5. Every loop on the body has a cadence cap and a pause condition.
- Stable object references through the HUD state hook.
- No secrets in code; credentials live in protected env files and runtime directories, never in the repo.
- No wildcard git adds — every commit names exact paths (this rule exists because of a real incident: see DECISIONS).
- Local models only. No cloud API in the request path of anything the TV does.
