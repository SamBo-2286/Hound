# From Old Hardware to Otto — How I Got Here

## Who I am, technically

I'm a self-taught AI engineer. I didn't come up through a CS degree or a lab job — I came up through
old hardware, downloaded tools, and things that broke in ways I had to understand to fix them. Every
system in this portfolio was built by my own hands, on hardware I own, and every incident along the way
is documented. The trajectory matters as much as the destination: the speed at which I pick up new
territory (inference optimization → agent orchestration → voice pipelines → edge deployment → shipped
product), and the habit of turning every failure into a rule that prevents its class.

The systems below are the path, in order of what they taught me — my written record starts with the
two-machine cluster, which is roughly when I began building in earnest. The destination is
**HOUND/Otto** — a local voice-first AI home base, detailed in the [case study](case-study-hound.md).

---

## The multi-agent pipeline that failed silently (n8n + Open WebUI)

**What it was:** a fully local six-step pipeline — PromptGenerator → Planner → PlanChecker → CodePlanner →
Coder → FinalCheck — where n8n took the output, wrote code into an isolated sandbox, ran it, and deployed to
the real filesystem only behind a human-approval webhook. No cloud APIs anywhere.

**What it taught me:** systems fail silently more often than they fail loudly. A regex that *matched* but
captured nothing made the pipeline "run successfully" while producing empty files. An n8n expression using
Jinja-style filters failed quietly because n8n's engine is JavaScript. A heredoc lost its newlines crossing
an SSH node, and the robust fix — base64-encoding the entire payload across the boundary — became a pattern
I reach for by default.

**Where it lives in HOUND today:** in the verification culture. HOUND's deploy gate doesn't trust "the build
exited 0" — it stamps SHA/BUILD_ID into every release, supports `--expect` strings that prove a specific
change shipped, and wire-verifies endpoints before anything is called done. Silent success is treated as
failure until proven otherwise.

---

## The two-machine cluster that taught me distribution (llama.cpp RPC)

**What it was:** pooling two separate PCs so the primary could run models larger than its own VRAM allowed,
by borrowing the second machine's RAM over llama.cpp's RPC backend. One rebuild session turned into five
compounding failures diagnosed in sequence: botched filesystem permissions, a missing `-DGGML_RPC` build
flag, a binary renamed between versions, a BIOS that wouldn't auto-boot the rebuilt drive, and finally an
RPC wire-protocol version mismatch — which crashed during model warmup rather than at connection, pointing
away from networking and straight at protocol drift.

**What it taught me:** distributed systems have failure classes, not just failure instances — reading each
error closely enough to *localize* it (network vs protocol vs hardware) beats retrying fixes. And a hard
tradeoff: RPC-hosted layers add per-token network overhead. That cluster was a capacity win, never a speed
win.

**Where it lives in HOUND today:** in the architecture decision to keep the interactive path free of runtime
network dependencies. HOUND's brain/body split is build-time distribution — the brain builds the complete
artifact, ships it through a gated script, and the body serves it standalone. The latency lesson from the
RPC cluster is why. The version-drift lesson is why every deploy stamps a SHA that exists in git, and why
the project has a "drift rule": never assume two machines hold the same thing.

---

## The infrastructure evolution (GTX 1080 → multi-V100 farm)

**What it was:** I built up my inference hardware incrementally and learned every layer of it myself —
driver and kernel issues, VRAM budgets, quantization tradeoffs (Q4_K_M for large models, Q8_0 where precision
matters), dense-vs-MoE placement across GPUs, model lifecycle management. Today that's a llama-swap-routed
pool of 17 registered models across 3× Tesla V100-SXM2 16GB and a GTX 1080, with 35B-class MoE models
serving at 70–110 tok/s. Everything local; no cloud
inference in the daily loop.

**What it taught me:** hardware-aware engineering. Model choice is a systems decision, not a leaderboard
decision — what fits, what's fast enough, what the memory bandwidth actually is.

**Where it lives now:** in HOUND's body design — the entire runtime runs on a 4-core CPU-only box with a hard
load-average budget, because I learned the hard way (five leaked ffmpeg encoders, 2s replies becoming 78s)
that CPU is the scarcest resource in a local system and it's spent before it's noticed.

---

## The project that stalled — and how I debugged myself (HOUND, Oct → Nov)

**What it was:** HOUND's second phase ran ~2.5 weeks and ~30 commits with **zero** features verified on the
actual TV. Sessions wrote code, wrote documentation about the code, and stopped before build/deploy/verify.
Uncommitted work piled up; nobody could say what was running on the body; services kept getting disabled
after crash cycles.

**What it taught me:** I wrote the stall up as a case file and diagnosed it as a *process* failure, not a
technical one — the deploy gate existed but nothing forced a session to complete it. The fix was
enforceable rules, not good intentions: commit on a work branch before deploying, one deploy script that
owns swap/rollback/verify, and a golden-path TV check gating every merge.

**Where it lives in HOUND today:** in the cadence that followed — features shipping and TV-verifying weekly
through November (lock flow, wake word v2, face scan, camera-as-eyes, motion alerts, theme system, voice
commands, assistant identity, intent layer, escalation, memory loop), every change carrying exactly one of
three labels: deployed, wire-verified, or TV-verified. The most important debugging I've done on this
project was on the project itself.

---

## Where I am now

Running and maintaining a complete local AI stack: a multi-GPU inference farm, a persistent-memory agent
system (migrated from Honcho to Hindsight — see the [memory-migration writeup](memory-migration.md)), and HOUND/Otto, a daily-driver
voice assistant I built end-to-end on constrained hardware. Next: fine-tuning the body model, and taking the
caretaker pattern further.

*Every claim on this page is backed by documented incidents in the project record. Ask me about any of them —
I kept the receipts.*
