# Recording Guide — HOUND Wake Word Training Data

**Date:** October 25, 2026
**Goal:** Collect training samples for the MFCC+LSTM classifier

---

## What You're Recording

The wake word detector uses an LSTM neural network that classifies audio chunks as "HOUND" (positive) or "not HOUND" (negative). The model was previously broken because it only had 16 training samples. We need 50+ samples of each type.

**Positive samples:** You saying "HOUND" clearly (the wake word)
**Negative samples:** Random speech, background noise, TV sounds, etc. (anything that's NOT "HOUND")

---

## How to Record

### Step 1: SSH into the body
```bash
ssh -o IdentityFile=~/.ssh/hound_body ollie@10.0.0.2
```

### Step 2: Record positive samples
```bash
/opt/ollie-body/hound-wake-venv/bin/python3 /opt/ollie-body/bin/record-samples.py \
  --positive --count 50
```

This will:
- Prompt you 50 times
- Record a 2-second clip each time
- Show a waveform visualization
- Let you re-record if the quality is bad (press SPACE)

### Step 3: Record negative samples
```bash
/opt/ollie-body/hound-wake-venv/bin/python3 /opt/ollie-body/bin/record-samples.py \
  --negative --count 50
```

For negatives:
- Speak random words ("hello", "test", "the quick brown fox")
- Read from a book
- Play random music/videos on the TV
- Try to mimic the ambient noise of the room

### Step 4: Verify recordings
```bash
echo "Positive samples:"
ls /home/ollie/.hound/wake-word-training/positive/*.wav | wc -l

echo "Negative samples:"
ls /home/ollie/.hound/wake-word-training/negative/*.wav | wc -l
```

You should see 50 each.

### Step 5: (Optional) Listen to a sample to verify
```bash
# Install aplay if not available: apt install alsa-utils
aplay /home/ollie/.hound/wake-word-training/positive/pos_000.wav
```

---

## Recording Tips

### For Positive Samples ("HOUND"):
- Stand at **TV distance** (3-6 feet) — that's where the C920 mic is
- Say "HOUND" with **normal conversation volume** — not whispering, not shouting
- Try different tones/emphases: "HOUND", "HOUND!", "houND"
- Say it from different angles relative to the camera
- Record in the actual room conditions (lights on/off, TV on/off)

### For Negative Samples:
- Speak random words — not "HOUND" in any form
- Read paragraphs from a book or website
- Play background music/TV sounds
- Try different ambient noise levels
- Mix of quiet and loud background

### Common Mistakes:
- ❌ Recording in silence (RMS will be too low)
- ❌ Recording too close to the mic (distorted audio)
- ❌ Recording "HOUND" variations that are too different (e.g., "Hound" capitalized differently doesn't matter — just say it naturally)
- ❌ Using the wrong audio device (the script uses device 5 = C920 mic)

---

## Troubleshooting

### "Device not found" error
Check available audio devices:
```bash
/opt/ollie-body/hound-wake-venv/bin/python3 -c "
import pyaudio
p = pyaudio.PyAudio()
for i in range(p.get_device_count()):
    info = p.get_device_info_by_index(i)
    if info.get('maxInputChannels', 0) > 0:
        print(f'Device {i}: {info[\"name\"]} ({info[\"maxInputChannels\"]} inputs)')
"
```

The C920 mic should be device 5. If it's different, update the script.

### Very low RMS values
The script shows RMS for each recording. If RMS < 0.01, the sample was too quiet. Press SPACE to re-record.

### No audio captured
Make sure the mic is connected to the C920 webcam (not the motherboard audio). The script uses device 5 specifically.

---

## After Recording — Training Tomorrow

Once you have 50+ samples of each, tell me and I'll:

1. **Copy samples** — scp WAV files from body → brain
2. **Train LSTM** — run on V100 GPUs (~5-10 min)
3. **Deploy model** — scp new model + metadata back to body
4. **Restart detector** — `systemctl --user restart hound-wake-word`
5. **Verify** — test on held-out samples, then TV test

When you're ready: just say "samples ready" and I'll run `python3 ~/hermes-workspace/hound/body/scripts/copy-and-train.py --epochs 100`.

---

## File Locations

| File | Location |
|------|----------|
| Recording script | `/opt/ollie-body/bin/record-samples.py` |
| Training script | `/opt/ollie-body/bin/train-lstm.py` |
| Positive samples | `/home/ollie/.hound/wake-word-training/positive/` |
| Negative samples | `/home/ollie/.hound/wake-word-training/negative/` |
| Output model | `/opt/ollie-body/wake-word-models/hound_classifier.onnx` |
| Model metadata | `/opt/ollie-body/wake-word-models/hound_metadata.json` |
| Detector service | `/opt/ollie-body/hound-wake-venv/bin/hound-wake-word-detector` |
