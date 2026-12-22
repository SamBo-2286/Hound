# HOUND Decisions & Patterns


---

## 2026-11-28 Otto identity: HOUND is the system, Otto is the assistant; Ollie→Otto→TV; deterministic intent layer
**Decision:** HOUND is the project/system — the wake word, lock-screen wordmark, and HUD footer all stay
HOUND. Otto is the assistant: the 3B body model's persona, the chat UI, and spoken self-reference.
`OTTO-GUIDE.md` v1 is Otto's canonical operating document; `BODY_SYSTEM_PROMPT` in `voice-bridge.py` is its
distilled version (a short prompt for the 4096-token model). If the two disagree, the guide wins — update
the guide first, the prompt second. Command chain: owner → Ollie (main AI, brain) → Otto (body) → TV. When Otto says "I will ask the main AI." (exact, final, byte-for-byte), Ollie takes over and
Otto speaks Ollie's answer. A deterministic intent layer was chosen (bridge-side
classification; action trigger lines leave the prompt) over prompt-only command handling.
**Evidence:** change approved 2026-11-28:
deployed `4ce022a` (gate exit 0), wire-verified (bridge line 85 "You are Otto…", chunk grep, identity smoke
test), TV-verified 2026-11-28 (voice name → Otto, placeholder, wordmark unchanged).
**Resolution:** Merged to master 2026-11-28 (`407ff43`).

---

## 2026-11-13 ToastSystem React.memo with no props blocks re-render
**Bug:** `ToastSystem` was wrapped in `React.memo(function ToastSystem() { ... })`. The component takes zero props. When `addToast` fired, the Zustand store tick changed → parent `HudFullBleed` re-rendered → but `memo({}) === memo({})` → `ToastSystem` was skipped → never read the new `toasts` array → toast never displayed.
**Fix:** Removed `memo` wrapper, changed to `export function ToastSystem()`. The component is lightweight (just maps a small array) and should re-render on every store tick change.
**Evidence:** The unlock toast (`s.addToast("success", "UNLOCKED")`) was confirmed in the dispatchLock callback via compiled chunk grep, but never appeared on screen. Health toasts worked because `ServiceHealth` is not memoized — it re-renders naturally when the `services` state changes.
**Pattern:** Never wrap a component in `React.memo` when it has no props. `memo` only helps when props change; with zero props, `memo` is a guaranteed no-op blocker. If a component reads from a store hook that changes every render, `memo` will block it.

---

## 2026-10-30 Wake word control: voice-bridge must relay wakeWordControl to detector
**Decision:** the HUD sends `wakeWordControl: start/stop` messages over the voice-bridge WebSocket when the lock state changes (WAITING → start, SCANNING → stop). The body's `voice-bridge.py` had no handler for these messages — they were silently dropped. The wake word detector reads `/tmp/hound-wake-word-control` for its start/stop commands. Without the bridge writing to this file, the detector stayed in "not listening" mode and never detected "HOUND". Fixed by adding `handle_wake_word_control()` that writes to the control file, and a `wakeWordControl` handler in the message routing. Also added `voice-bridge.py` to `deploy.sh ITEMS` so it ships on future deploys.
**Evidence:** after the Oct 29 reboot, HUD logs showed `wakeWordControl: start` messages being sent, but bridge logs showed no handler matching — the messages were silently dropped. Detector logs showed "not listening until HUD sends 'start'" and no triggers. After the fix, bridge logs show `wakeWordControl: start` → control file written → detector "now listening" → triggers fire. Confirmed on TV.
**Pattern:** when a bridge message type is not in the handler list, it is silently dropped. Always check the bridge's routing for every message type the HUD sends.

---

## 2026-10-25 Wake word samples must be recorded where the detector listens
A model scored a training clip 0.97 but live body-mic speech about 0.01. The training clips were recorded on a
different mic, distance and room, and MFCC features shift between environments. Record positive and negative
clips on the body at TV distance (8-12 ft) with the TV playing, train on one session and test on a separate
held-out session. **Pattern:** a high score on training data proves nothing about deployment.

## 2026-10-25 Two wake-word implementations exist
The body service `hound-wake-word` runs the custom MFCC+LSTM ONNX classifier (`hound-wake-word-detector`). A
separate openWakeWord-based `wake-word-detector.py` (alexa_v0.1 + verifier) also exists. They differ in config,
ports and failure modes. Check `pgrep -fa wake-word` and `systemctl --user cat hound-wake-word` before assuming
the repo code is what is running.

## 2026-10-25 Audio device indices shift between boots
The C920 microphone was index 5 on one boot and 0 on the next. Do not hardcode the index; probe
`get_device_count()` / `get_device_info_by_index()` or select by name. The C920's PulseAudio level
was -50 dB (effectively muted) until raised by 20 dB.

## 2026-10-25 V100 (compute capability 7.0) and PyTorch
Newer CUDA builds of PyTorch can lack V100 kernels (`no kernel image is available`). Test a tensor on cuda before
training and fall back to CPU; for this ~56K-parameter model, 100 epochs on CPU takes seconds.

## 2026-10-25 HUD came back locked after login (kiosk localStorage)
A persisted `isLocked` made the HUD restore a locked state after login. Project records indicate that
localStorage use was removed by a later change (unverified). Do not "fix" such bugs by deleting `/tmp/chromium-profile` or its Local Storage: it holds
the HUD password hash and settings, and the cause is in the code.

## 2026-10-24 Wake word: custom MFCC+LSTM classifier on the body
**Decision:** energy VAD → librosa MFCC (13) → small LSTM → ONNX on the body CPU, trained on the brain V100.
Detector sends `{type:"wakeWord"}` to `ws://127.0.0.1:8092`; the bridge relays it to the HUD.
**Rejected:** Porcupine (needs an account and a cloud call to build the keyword), Whisper (too heavy for a
one-word trigger). The earlier note that openWakeWord "cannot train custom keywords" was wrong: it has a
training pipeline; it was simply not tried. Pretrained openWakeWord models only detect their own word, so
`alexa_v0.1` can never detect "hound".
**Caveat:** 39 positive + 50 negative clips is small. The first trained model output a constant, so its
reported metrics were meaningless. Judge the model by the TV test, not by the reported metrics.
**Pattern:** a metric from a tiny test split proves nothing; check that the model's output varies with input.

## 2026-10-23 next.config.js is the config in use
`next.config.js` (no-cache headers for the kiosk) is tracked and is what the build uses. `next.config.mjs`
is never read when `.js` exists, so its `ignoreBuildErrors` never applied. That is good: `tsc` must block bad
builds. Plan: archive the `.mjs` in its own change and prove it with a deploy.
**Update 2026-12-22:** `.mjs` has since been removed from this repo.

## 2026-10-22 Commit policy
Ollie commits on `work/<topic>` branches, by exact path, never to `master`, never pushes. Commit BEFORE
deploying so the SHA stamped into `DEPLOY_INFO` exists in git. The owner's TV check gates the merge to `master`.
**Why:** uncommitted work piled up across cards and nobody could say what was running on the body.

## 2026-10-22 Repo layout and guardrails
The git root is the home directory, not the project. A pre-commit hook blocks any staged file outside
`hermes-workspace/hound/` and `.hermes/profiles/ollie/REF-*`. The working repo has no remote;
this public repo is a fresh curated build with only HOUND files.
**Pattern:** with a home-directory repo, never use wildcard adds.

## 2026-10-22 Deploy gate is `scripts/deploy.sh`
Key-based ssh, explicit file list (not `.`), previous release kept in `.prev`, automatic rollback if the swap or
verify fails, `DEPLOY_INFO` stamped with SHA/branch/tree/BUILD_ID, optional `--expect STRING` to prove the
change shipped, camera preflight, kiosk restart for either unit scope. Flags and exit codes: see its header.
**Why a script:** the manual 8-step gate was skipped because it was tedious. **Supersedes:** the manual
gate, "BUILD_ID mismatch → wipe before extract" (2026-10-18) and the `.next.prev` rollback in older docs.
**Pattern:** install scripts from a checksummed file, never by retyping. A one-character typo (`DIRNY` for
`DIRTY`) passed `bash -n` and broke every run under `set -u`.

## 2026-10-22 Credentials
The body password was rotated and ssh uses a key. Passwords in docs and skills are gone. Treat any password
that ever appeared in a doc, skill or chat as burned.

## 2026-10-22 Kiosk profile is not a cache
`chromium-kiosk` is a **user** unit with `--user-data-dir=/tmp/chromium-profile`. That directory holds the
HUD's localStorage (lock password hash, settings), and `/tmp` on the body is tmpfs, so it resets on reboot
anyway. Never `rm -rf` it to fix "stale" pages: chunk filenames are hashed, so a restart (done by
`deploy.sh`) is enough.

## 2026-10-18 Face unlock bug: `useDetector` fired without the wake word
`useDetector` started polling when `isLocked` became true and ignored `faceScan`. Fixed: both must be true.
**Verify:** `grep faceScan lib/useDetector.ts` shows `isLocked && faceScan`.
**Pattern:** when a hook depends on several conditions, check all of them.

## 2026-10-18 MJPEG is the heart of the system
A disabled/dead `hound-mjpeg` means no feed, so the detector goes idle and face unlock does nothing.
Always check `curl -s http://127.0.0.1:8084/ | wc -c` first (over 100000 = alive). The detector resumes by
itself when the feed returns; fix upstream before downstream.

## 2026-10-13 Zombie ffmpeg after kills
`kill -9` on ffmpeg left zombies holding `/dev/video0`. Stop `hound-mjpeg` first, then `pkill -f ffmpeg`, then
start. **Pattern:** stop the parent before killing children.

## 2026-10-13 Camera state storm: `setCameraOn(false)` every tick
Act only on transitions (on→off), not every tick. **Pattern:** edge-triggered, not level-triggered.

## 2026-10-11 C920 freeze / USB autosuspend
Symptom: feed ~22 bytes, ffmpeg alive but blocked. A udev rule
(`/etc/udev/rules.d/99-c920-no-autosuspend.rules`) disables autosuspend; `power/autosuspend_delay_ms` reads
`-1000` when it works. `mjpeg-watchdog.timer` was tried and is now **disabled** (replaced by the keepalive in
`mjpeg-stream.py`). The camera can still freeze; the fix is a physical replug plus stop/start of `hound-mjpeg`.

## 2026-10-11 Competing MJPEG processes
A system-level `mjpeg-stream.service` duplicated the user-level one. Only `hound-mjpeg.service` (user) runs.

## 2026-10-11 Port drift between brain and body
Brain copies of scripts had stale ports (8082/8083) while the body ran 8084/8085.
**Pattern (the drift rule):** never copy a brain file over a body file; edit each in place.

---

## 2026-11-12 Feature phases complete: all features deployed and TV-verified
**Decision:** the phase plan was outdated — all display-panel, theme, toast+sentiment, health-monitor, voice-command-registry, and password-hash work is deployed and TV-verified. The plan was rewritten to reflect that remaining work is code debt (#1-#4), integration gaps (toast integration, light mode), cosmetics, and the public-release layer. Implementation order: debt #1→#2→#3→#4, then toast integration, light mode, cosmetics, vault graph canvas.

## 2026-10-30 Model swap: Qwen2.5-VL-3B (vision) replaces Qwen2.5-3B (text-only)
**Decision:** replaced `/opt/ollie-body/models/qwen2.5-3b-instruct-q3_k_m.gguf` with `Qwen2.5-VL-3B-Instruct-Q4_K_M.gguf` (1.9 GB) + `mmproj-Qwen2.5-VL-3B-Instruct-Q8_0.gguf` (845 MB). Rebuilt `llama-server` from source with `-DGGML_MTMD=ON` to enable multimodal support. Updated `hound-body-model.service` to load both files with `--mmproj`. Service restarts automatically via systemd.
**Why:** the old `qwen2.5-3b-instruct` model had no vision support — it accepted `image_url` payloads but returned broken/truncated text. Camera-as-eyes was non-functional because the bridge sent base64 frames and the model couldn't process them. The new model processes vision payloads natively.
**Evidence:** test with a red square image → model replied "The color in the image is bright red." Prompt caching active (416/417 tokens cached on repeat). ~0.6 tok/s on i5-7400 CPU, ~4 min load time post-reboot.
**Trade-offs:** 4 min model load time vs instant text model. Vision capability enables camera-as-eyes. CPU budget: model uses ~4.2 GB RAM (vs ~2.4 GB for old model), still within the 24 GB total.

## 2026-10-30 MJPEG client limit increased to 6
**Decision:** `MAX_CLIENTS` in `/opt/ollie-body/bin/mjpeg-stream.py` changed from 3 to 6. The HUD feed viewer and the face detector each hold a persistent HTTP connection to the MJPEG stream (GET requests streaming multipart frames). The camera-eyes feature adds a third persistent client (the voice bridge's `aiohttp` grab). With the old limit of 3, the bridge would get 503 errors as soon as the HUD and detector were both connected.
**Evidence:** bridge logs showed "503 Too Many Clients" on every `capture_frame()` call. `curl -s http://127.0.0.1:8084/ | wc -c` confirmed the server was alive and producing data, but the bridge's HTTP client was rejected. After patching to 6 and restarting `hound-mjpeg`, the bridge successfully grabbed frames (34,882 bytes on verification).

## 2026-10-30 aiohttp replaced urllib.request for MJPEG frame capture
**Decision:** `capture_frame()` was rewritten to use `aiohttp.ClientSession().get()` + `iter_any()` instead of `urllib.request.urlopen()`. `urllib.request.urlopen()` performs blocking synchronous I/O on the event loop thread — even with `asyncio.wait_for(timeout=5.0)` wrapping the call, the timeout cannot interrupt a blocking socket read. This caused 2+ minute hangs when the MJPEG server was slow or the stream was partial.
**Evidence:** bridge hung for 120+ seconds on every camera request. `asyncio.wait_for` raised `TimeoutError` but the underlying `urlopen()` call was already in progress and never returned. After switching to `aiohttp`, frame capture completes in <5 seconds and timeouts work correctly.

## 2026-10-30 Camera as eyes architecture
**Decision:** on-demand frame capture — the bridge grabs one JPEG from the MJPEG stream on each camera request, resizes to 224×224 (matching the body model's expected input size), encodes as base64 data URL, sends to the model via OpenAI-compatible API at `http://127.0.0.1:8093/v1/chat/completions`. The model returns a text description relayed back to the user. HUD shows a green pulse indicator during capture.
**Rejected:** streaming frames continuously or keeping a persistent connection to the model. The CPU budget constraint (loadavg < 1.5) means frame capture must be strictly on-demand, one frame per request.

---

## Patterns
1. **MJPEG first.** If anything camera-related fails, check the feed size before anything else.
2. **Parent before child.** Stop the parent service before killing children; fix upstream before downstream.
3. **Edge-triggered state.** Act on transitions, not on every tick.
4. **Check both conditions.** If a feature needs two conditions, test both.
5. **Deploy only via `deploy.sh`.** It owns the swap, rollback and verification.
6. **Edit in place on the body** (drift rule). One change at a time.
7. **Label what you verified:** deployed / wire-verified / TV-verified.
8. **Install scripts and docs from checksummed files**, not by retyping.

## 2026-10-28 Lock design: single lockState decides all unlock behavior
**Decision:** one `lockState` (UNLOCKED, WAITING, SCANNING, PASSWORD) controls the wake word listener, the face detector, and the password box. Only a correct password unlocks. A bridge message of type "unlocked" is ignored.
**Evidence:** `lib/lock-fsm.ts` + 12 tests, deployed febf110, 6-step TV check passed on 2026-10-28.

## 2026-11-15 D8 Polling batch: tree-shake fix + React hook-call fix
**Bug (tree-shake):** `poll-batch.ts` was absent from all client chunks. Turbopack treated it as server-side code. **Fix:** `"use client"` as line 1. Deployed 2026-11-15 (SHA 7b130d5), TV-verified.
**Bug (hook-call):** `usePollBatch` called inside `useEffect` callbacks — violated React Rules of Hooks (#321). **Fix:** lifted hook to component top level, wrapped callbacks in `useCallback`. TV-verified 2026-11-15.
**Resolution:** Both bugs resolved. D8 TV-verified 2026-11-15, SHA 7b130d5.

## 2026-10-28 Camera feed: delay and freeze came from frame backlog and undrained ffmpeg pipe
**Decision:** the fix is in `mjpeg-stream.py`: newest-frame-only reader (`read1()`), publish only the newest complete frame, `-nostdin -nostats -loglevel warning`, a stderr drain thread. Not a stale-connection issue.
**Evidence:** reproduced both bugs (delay = frames queued up, freeze = undrained output), fixed, feed alive, confirmed on TV.

## 2026-10-28 Process: multi-file changes land as a tested patch; Ollie applies with a guarded script
**Decision:** for changes touching several files (camera fix, lock flow), have the code + tests written as one tested patch, then Ollie applies and deploys via the guarded script. Hand-editing across 3 files caused a break on Oct 27.
**Evidence:** the camera and lock fixes were written as a tested patch, applied by Ollie's script, deployed via deploy.sh, TV-verified.

## 2026-12-22 — Hardcoded lock credentials removed from source

Pre-launch review caught a hardcoded lock-screen username/password in
`components/hound-screen.tsx`. The repo had been public for about an hour before
it was caught and re-privatized. Fix: credentials now come from
`NEXT_PUBLIC_HOUND_*` env vars with a fail-closed login check; git history was
rewritten with `git filter-repo` so the value appears in no commit; the exposed
password is treated as compromised and rotated by the owner. Lesson: the
sanitization sweep checked docs and filenames, not credential-shaped constant
assignments inside code — grep for `PASS|SECRET|TOKEN` assignments before every
publish, and prefer server-side validation over client-side compares.
