# Case Study: HOUND / Otto — Local Voice-First AI Home Base

## What I was trying to do

I wanted an always-on AI presence in my home that I could talk to from across the room — fully local, no cloud APIs anywhere in the loop, running on hardware I own. The concrete goal: a TV kiosk that locks when idle, unlocks when I say a custom wake word ("HOUND") and my face is verified, then presents a HUD where I can speak to a local LLM, ask it to look through the camera ("what do you see?"), get spoken answers back, and have the assistant remember things across sessions. It's also the working prototype for a caretaker-style AI pattern — observe, extract what matters, keep an updated picture, act from it.

## What I used

- **Two machines, brain/body split.** Brain (build + inference): Ryzen 5 5500, 46GB RAM, 3× Tesla V100-SXM2 16GB + GTX 1080, Ubuntu 24.04. Body (serve-only): Intel i5-7400, 4 cores, no GPU, Debian 13 — the entire runtime system runs on the body's CPUs.
- **HUD:** Next.js served to a 1280×1024 Chromium kiosk on the TV. 17-state pixel avatar, lock screen, panels (chat, camera feed, system stats, vault graph, themes).
- **Nine systemd user services on the body:** HUD (:3000), WebSocket voice bridge (:8092), Whisper STT (:8090), TTS (:8091), local LLM (:8093, Qwen2.5-VL-3B, CPU-only, ~0.6 tok/s on demand), MJPEG camera stream (:8084/8085), YOLOv8n detector (:18765), wake-word detector, kiosk.
- **Camera pipeline:** C920 → ffmpeg → MJPEG stream → detector + HUD + on-demand frame grabs.
- **Custom wake word:** energy VAD → librosa MFCC → small LSTM (~56K params) → ONNX. Trained on the brain's V100, inferred on the body's CPU. Rejected Porcupine (requires a cloud account to build the keyword) and Whisper (far too heavy for a one-word trigger).
- **Face pipeline:** YOLOv8n person detection → face_recognition match against a reference face.
- **Deploy gate:** one script — build on brain, tar the whole tree, wipe-and-extract on body, restart, wire-verify, with automatic rollback and SHA/BUILD_ID stamping on every release.

## What went wrong / what I had to figure out

The system looked finished for weeks while not actually working. The reasons it wasn't are the most instructive part of the project.

**A reconnect storm from one unstable object.** `useHudState()` returned a fresh object per render. Every React effect keyed on that object tore down and rebuilt on every render — 58,000 WebSocket connect/disconnect cycles in 30 minutes. The fix was one stable object reference; the commit became a load-bearing rule in the codebase ("never introduce per-render object identities into effect dependencies").

**A CPU-budget death spiral.** Five leaked ffmpeg encoder processes pinned the body's load average at 5.8. The body has 4 cores and the local model needed load under ~1.5 for 2-second replies. With the encoders leaking, replies went from 2s to 78s, the bridge timed out, and the system fell back to "no model available." Every subprocess since has had to ship with a reap path, and the incident became a hard project rule: anything that polls or infers on the body gets a cadence cap and a pause condition.

**A note on the speed numbers.** Three figures appear across these docs, each measuring a different lane. **~0.6 tok/s** is the body's 3B vision-language model generating on the i5-7400's CPUs — measured on a vision-payload test (the camera-as-eyes path); it is the fast lane's ceiling, which is why short answers stay short and hard questions escalate. **70–110 tok/s** is the brain's 35B-class MoE across three V100s — the escalation lane's reasoning throughput. The **2-second reply** in the death-spiral story above is the fast lane's end-to-end voice round-trip for a short answer at healthy load — the same round-trip degraded to 78s when leaked encoders pinned the box at load 5.8.

**A wake word that scored 0.97 in training and 0.01 in production.** The first classifier aced its validation clips and missed every real utterance from across the room. Cause: training clips were recorded on a different mic, at a different distance, in a different room — MFCC features shift between environments. A high score on training data proves nothing about deployment. Fix: record all clips on the body itself, at TV distance (8–12 ft), with the TV playing; train on one session, test on a separate held-out session.

**Silent failures, three times over.** (1) The voice bridge had no handler for `wakeWordControl` messages, so they were silently dropped — the HUD was sending "start listening" into a void and the detector never woke. (2) Frame capture used `urllib.request.urlopen()` inside an async loop; a blocking socket read cannot be interrupted by `asyncio.wait_for`, so every camera request hung 2+ minutes despite a 5-second timeout — fixed by moving to `aiohttp` with `iter_any()`. (3) A zero-props component wrapped in `React.memo` never re-rendered, so unlock toasts sat in the store forever, invisible. The pattern: in this system failure modes are silent, so every message type and render path had to be verified explicitly, never assumed.

**Camera-pipeline physics.** Feed delay and freeze weren't network problems — they were a frame backlog (the reader was queuing old frames) and an undrained ffmpeg stderr pipe. Fixed with a newest-frame-only reader, publish-latest-complete-frame, and a dedicated drain thread. Also: the C920's USB autosuspend froze the feed (~22 bytes per response) until a udev rule disabled it, and the MJPEG server's client cap returned 503s to the camera-eyes feature as soon as the HUD and detector each held a persistent connection.

**The process failure was the real bug.** For ~2.5 weeks and ~30 commits, zero features were verified on the TV: sessions edited code, wrote documentation about the code, and stopped before build/deploy/verify. Uncommitted work piled up, nobody could say what was running on the body, and services kept getting disabled after crash cycles. I wrote the stall up as a case file, diagnosed it as a process failure rather than a technical one, and fixed it with enforceable rules: commit on a work branch before deploying, one deploy script that owns swap/rollback/verify, and a golden-path TV check gating every merge. After that, features shipped and verified weekly — lock flow, wake-word v2 (tiny LSTM, threshold 0.05), face scan, camera-as-eyes, motion-alert recorder, theme system, voice-command registry, then a full communications layer: assistant identity ("Otto"), a deterministic intent layer that classifies commands before the model ever sees them, escalation to the main AI for hard questions, and a memory loop that logs interactions and distills them into the assistant's operating guide on a weekly job.

## Outcome

A daily-driver system. The golden path runs end-to-end: idle → lock → say "HOUND" → face scan → unlock → speak to the assistant → ask it to look at the camera → idle → relock. Nine services boot-persistent, load average holding under budget (~1.1 with the kiosk running), 238 commits since October in the private working repo (this public repo is a curated snapshot of that history), and every change labeled with exactly what was proven: deployed (gate exit 0), wire-verified (endpoint checks with output), or TV-verified (checked on the actual display). The assistant answers from a CPU-only 3B vision-language model (~0.6 tok/s, on demand — the tight CPU budget is the design constraint, with capacity expanding as hardware does), handles a deterministic command layer without burning model tokens, and escalates to the full local AI stack when a question is beyond it.

## What I'd do differently

Verify on target hardware from day one. The wake-word mismatch and the TV-verification stall came from the same root: testing in an environment that wasn't the deployment environment. Had the first rule been "nothing counts as verified until it runs on the body, at TV distance, on the real TV," I'd have saved the two-and-a-half-week stall — and the stall itself turned into the best documentation the project ever produced.

---

**Skills demonstrated:** resource-constrained systems engineering (CPU budgets, subprocess lifecycle, edge-triggered state), ML pipeline discipline (train/deploy environment matching, held-out sessions, model selection under constraints), debugging silent-failure modes across frontend/backend/hardware boundaries, full-stack + systems integration (Next.js, WebSockets, ffmpeg, systemd, ONNX, YOLO), deploy automation with rollback, and converting a process failure into enforceable engineering rules.
