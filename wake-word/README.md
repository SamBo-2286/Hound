# Wake word — custom MFCC + LSTM classifier

The body runs on a 4-core CPU with no GPU and no ML framework, so the wake word is a small hand-trained classifier exported to ONNX.

## Pipeline

```
audio chunks → energy VAD → MFCC (librosa, 13 coeffs, 80 frames)
            → LSTM (2 layers, 64 hidden) → FC(32) → binary "HOUND" / not
```

- **~56K parameters**, 227 KB ONNX (`hound_classifier.onnx`), trained on a V100, inferred on CPU.
- Commercial alternatives (Porcupine) were evaluated and rejected — a cloud account dependency conflicts with the local-first constraint.
- Runtime detector: `hound-wake-word-detector-v2.py`; the superseded v1 lives in `archive/`.

## What's here

| File | Role |
|---|---|
| `train-hound-classifier.py` / `-v2.py` | Train the MFCC+LSTM classifier from a samples directory |
| `train-hound-keyword.py` | Porcupine-path keyword trainer (kept for the record; not used in production) |
| `copy-and-train.py`, `diagnose-features.py` | Sample staging and feature diagnostics |
| `hound-wake-word-detector-v2.py` | Runtime detector (energy VAD + MFCC + ONNX inference) |
| `archive/` | The superseded v1 detector, kept for reference |
| `fix-c920-mic-gain.sh` | Mic gain fix for the C920 (input-device tuning) |
| `hound_classifier.onnx` + `hound_metadata.json` | The trained model and its normalization metadata |
| `training-guide.md` | How the training data was recorded and why |

## What's not here

**The training audio.** 89 clips (39 positive "HOUND" samples, 50 negatives) of personal voice recordings live on the body, not in this repo — see [../docs/EXCLUDED.md](../docs/EXCLUDED.md). To retrain from scratch: record samples per `training-guide.md`, point the trainers at them (`HOUND_SAMPLES_DIR` for `diagnose-features.py`), and run training.

## The lesson this directory exists for

The first model validated at 0.97 on a held-out set and scored **0.01 in production** — the training environment and the deployment environment heard different audio (mic, gain, room, TV noise). Lab metrics from a random split were meaningless. The model is now judged by one test: does it wake on the couch, at volume, with the TV on, and stay quiet otherwise. Threshold tuning happens against real living-room audio.
