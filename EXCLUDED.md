# Excluded from this repo — sanitization manifest

This is a curated public repo built from a private working tree. Everything below was deliberately left out. The code, scripts, model artifact, and docs included here contain no personal data, no credentials, and no audio or biometric material — verified by sweep before publishing.

## Biometric and personal data

| Item | Why excluded |
|---|---|
| Face reference images and encodings | Biometric data. `face-verify.py` reads them from a runtime directory on the body; they never live in any repo. |
| Wake-word training audio (`*.wav`, 89 clips) | Personal voice recordings. Training scripts and the recording guide are included; the samples are not. |
| `interactions.jsonl` | Conversation log between the assistant and the household. Runtime file on the body, never committed. |
| Vault graph data (`graph.json`) | Derived from a personal notes vault; structure is personal. The bridge code that computes it is included; the data is not. |
| `OTTO-GUIDE.md` | The assistant's living memory document contains household details. The distilled, clean system prompt (`otto-prompt.txt`) is included instead. |

## Credentials and secrets

No credentials, API keys, or tokens appear anywhere in this repo. The escalation gateway's configuration is read from environment variables with generic defaults (`HOUND_VAULT`, `HERMES_BIN`, `HERMES_PROFILE`); personal absolute paths were replaced during sanitization. A `.gitignore` guard section blocks future accidental adds of `*.wav`, `interactions.jsonl`, `.hound/`, and face-ref files.

## Internal working documents

Operational and AI-assisted-development workflow docs (status files, backlogs, session closures, work orders, design briefs, reference notes) belong to the private working tree, not to a public audience. The engineering history worth sharing is preserved in [docs/DECISIONS.md](docs/DECISIONS.md) — real incidents, decisions, and patterns — and in the project's case study.

Also excluded: an early wake-word evaluation report (metrics from a model whose lab numbers didn't survive production; the honest version of that story is in the case study) and a legacy deploy script (superseded by the deploy gate in `deploy/`).

## Build and media artifacts

`.next/`, `node_modules/`, `__pycache__/`, TypeScript build info, deploy metadata, and personal video recordings (camera test footage, TV-test recordings) are not part of the source. The demo video is hosted as a GitHub Release asset rather than committed to the repo.

## Verification

Before publishing, the tree was swept for: personal paths, personal names and places, credential patterns (`api_key`, `token`, `secret`, `password` outside legitimate UI/logic uses), and biometric file types. All clean. All Python and shell files pass syntax checks.
