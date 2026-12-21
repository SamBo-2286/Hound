# Building Agent Memory That Actually Helps — Honcho to Hindsight

> Migration path confirmed 2026-12-09: Honcho → Hindsight (Mem0 was evaluated but never stuck).

## What I was trying to do

Give my local AI agent persistent memory: facts and preferences that survive across sessions, get injected
into context automatically, and make the assistant measurably better at my actual work over time — fully
local, no cloud memory services.

## What I used (first attempt)

**Honcho**, self-hosted: Docker Compose stack with an API service, Postgres, Redis, and four workers
(including a consolidation "dream" worker). Dialectic reasoning for user representation, auto-injected
summaries per turn. Local models for extraction and embeddings.

## What went wrong

**Failure 1 — infrastructure fragility and silent drift.** The memory system broke silently: the extraction
deriver kept falling back to a default cloud provider instead of my configured local one. Rather than guess
at config typos, I opened a shell inside the running container and inspected the actual Pydantic settings
schema in Python. The fork I'd cloned expected old config field names (`PROVIDER`, `MODEL`) that upstream had
renamed into a structured `MODEL_CONFIG` object — and Pydantic silently dropped the unknown fields instead
of erroring. My configuration was being ignored entirely, with no error anywhere. Lesson: check a service's
*actual* current schema against source before trusting a fork's example config.

**Failure 2 — the deeper one: a memory system that stores everything understands nothing.** Honcho was too
indiscriminate. It captured transient state (ports, PIDs, "currently running" facts) into long-term memory,
polluting every future turn's injected context — while still missing the things that actually mattered.
The agent couldn't recall important facts and could recall noise. At that point the problem wasn't the
infrastructure; it was the design: indiscriminate capture makes memory a liability.

## The migration

I evaluated the options honestly — patch the fork, run vanilla upstream, or drop the service entirely for
something simpler (Mem0 surfaced as a lighter in-process option but never stuck in practice). The answer
was **Hindsight**: a local memory system (embedded-Postgres backend) built around three operations:

- **retain** — atomizes conversation into discrete facts at write time (not whole-session blobs)
- **recall** — semantic + keyword + entity-graph retrieval at read time
- **reflect** — synthesizes reasoned answers across stored memories

Extraction runs locally (a 9B model on the GTX 1080), with JSON-schema enforcement via `response_format`
compiled to a grammar by the local llama-server — so malformed extractions drop to near zero instead of
silently corrupting the store. Memory banks are shared across agent profiles by design.

## Where it stands now (active, not finished)

This is a living system and I tune it against real usage, not theory. Current work: filtering transient-state
pollution (a recall score floor and injection budget tuning), managing consolidation without bulk re-embedding,
and running a weekly distillation job that compresses interaction logs into a small operating guide the
HOUND assistant loads as its system prompt — memory that compounds into behavior, not just retrieval.

## What I'd do differently

Evaluate what a memory system *rejects* before evaluating what it stores. Capture quality is the whole game;
storage is cheap. And: verify a dependency's live schema against its source before building on a fork's
documentation — the Honcho detour cost real time that direct source inspection would have shortened.

---

**Skills demonstrated:** build-vs-switch infrastructure decisions on real tradeoffs, root-cause diagnosis of
silent configuration drift (container inspection, schema verification), treating memory systems as
context-quality problems rather than storage problems, local-first AI infrastructure (schema-enforced
extraction, local embedding/extraction models, embedded-Postgres memory store).
