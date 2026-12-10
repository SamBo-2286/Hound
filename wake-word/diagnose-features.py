#!/usr/bin/env python3
"""Diagnose why the wake word model is degenerate — check features, split, etc."""
import numpy as np
import librosa
import glob
import json
import os

SAMPLE_RATE = 16000
MAX_FRAMES = 80
N_MFCC = 13

# Load metadata from the current model
with open('/tmp/hound-train-output/hound_metadata.json') as f:
    meta = json.load(f)
print(f"Model normalization: mean={meta['normalization']['mean']:.6f}, std={meta['normalization']['std']:.6f}")
print()

# Extract features from a few samples
DATA_DIR = os.environ.get("HOUND_SAMPLES_DIR", ".")
pos_files = sorted(glob.glob(os.path.join(DATA_DIR, 'hound_*.wav')))
neg_files = sorted(glob.glob(os.path.join(DATA_DIR, 'neg_*.wav')))

def extract_and_stats(path):
    audio, sr = librosa.load(path, sr=SAMPLE_RATE, mono=True)
    mel = librosa.feature.melspectrogram(y=audio, sr=sr, n_mels=40, hop_length=512, win_length=2048, n_fft=2048)
    mel = librosa.power_to_db(mel, ref=np.max)
    mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=N_MFCC, hop_length=512, win_length=2048, n_fft=2048)
    mfcc = mfcc.T
    # Apply dataset-level normalization
    mfcc = (mfcc - meta['normalization']['mean']) / meta['normalization']['std']
    if len(mfcc) > MAX_FRAMES:
        mfcc = mfcc[:MAX_FRAMES]
    else:
        pad = MAX_FRAMES - len(mfcc)
        mfcc = np.pad(mfcc, ((0, pad), (0, 0)), mode='constant')
    return mfcc

print("=== MFCC feature statistics (per sample, AFTER normalization) ===")
print()
for i in range(min(5, len(pos_files))):
    mfcc = extract_and_stats(pos_files[i])
    print(f"Positive {pos_files[i].split('/')[-1]:20s}: mean={mfcc.mean():.4f}, std={mfcc.std():.4f}, "
          f"min={mfcc.min():.4f}, max={mfcc.max():.4f}, len={mfcc.shape[0]} frames")

print()
for i in range(min(5, len(neg_files))):
    mfcc = extract_and_stats(neg_files[i])
    print(f"Negative {neg_files[i].split('/')[-1]:20s}: mean={mfcc.mean():.4f}, std={mfcc.std():.4f}, "
          f"min={mfcc.min():.4f}, max={mfcc.max():.4f}, len={mfcc.shape[0]} frames")

print()
print("=== Feature variance comparison ===")
print("(Low variance = features look the same for all inputs)")

pos_features = []
neg_features = []
for f in pos_files:
    mfcc = extract_and_stats(f)
    pos_features.append(mfcc.flatten())
for f in neg_files:
    mfcc = extract_and_stats(f)
    neg_features.append(mfcc.flatten())

pos_arr = np.array(pos_features)
neg_arr = np.array(neg_features)
all_arr = np.concatenate([pos_arr, neg_arr])

print(f"Overall mean across all features: {all_arr.mean():.4f}")
print(f"Overall std across all features: {all_arr.std():.4f}")
print()

# Check if positive and negative features are distinguishable
pos_mean = pos_arr.mean(axis=0)
neg_mean = neg_arr.mean(axis=0)
diff = np.abs(pos_mean - neg_mean)
print(f"Difference between positive and negative mean features:")
print(f"  Max difference per feature: {diff.max():.4f}")
print(f"  Mean difference per feature: {diff.mean():.4f}")
print(f"  Std of difference per feature: {diff.std():.4f}")

# Per-MFCC-coefficient stats (averaged over frames)
print()
print("=== Per-MFCC-coefficient comparison (pos vs neg) ===")
pos_coeff_stats = []
neg_coeff_stats = []
for c in range(N_MFCC):
    p = pos_arr[:, c::N_MFCC].mean()  # average over all frames and samples for this coefficient
    n = neg_arr[:, c::N_MFCC].mean()
    pos_coeff_stats.append(p)
    neg_coeff_stats.append(n)
    diff = abs(p - n)
    print(f"  MFCC {c:2d}: pos={p:8.4f}  neg={n:8.4f}  diff={diff:.4f}")

print()
# Check audio durations
print("=== Audio durations ===")
for f in pos_files[:3]:
    audio, _ = librosa.load(f, sr=SAMPLE_RATE, mono=True)
    print(f"  {f.split('/')[-1]:20s}: {len(audio)/SAMPLE_RATE:.2f}s ({len(audio)} samples)")
for f in neg_files[:3]:
    audio, _ = librosa.load(f, sr=SAMPLE_RATE, mono=True)
    print(f"  {f.split('/')[-1]:20s}: {len(audio)/SAMPLE_RATE:.2f}s ({len(audio)} samples)")

print()
# Check how many frames each sample produces before truncation
print("=== Frames per sample ===")
for f in pos_files[:3]:
    audio, sr = librosa.load(f, sr=SAMPLE_RATE, mono=True)
    mel = librosa.feature.melspectrogram(y=audio, sr=sr, n_mels=40, hop_length=512)
    mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=N_MFCC, hop_length=512)
    mfcc = mfcc.T
    print(f"  {f.split('/')[-1]:20s}: {len(mfcc)} frames (max={MAX_FRAMES}, cutoff={len(mfcc) > MAX_FRAMES})")
for f in neg_files[:3]:
    audio, sr = librosa.load(f, sr=SAMPLE_RATE, mono=True)
    mel = librosa.feature.melspectrogram(y=audio, sr=sr, n_mels=40, hop_length=512)
    mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=N_MFCC, hop_length=512)
    mfcc = mfcc.T
    print(f"  {f.split('/')[-1]:20s}: {len(mfcc)} frames (max={MAX_FRAMES}, cutoff={len(mfcc) > MAX_FRAMES})")
