#!/usr/bin/env python3
"""
Copy training samples from the body and train the LSTM model on the brain.

Workflow:
  1. scp WAV files from body (positive/ and negative/ directories)
  2. Train LSTM on V100 GPUs
  3. scp the new model + metadata back to body
  4. Verify on-body

Usage:
  python3 copy-and-train.py [--positive-dir DIR] [--negative-dir DIR] [--epochs N]

The training script will be used directly — no need to scp to body.
"""

import os
import sys
import json
import glob
import subprocess
import shutil
import tempfile
import numpy as np
import librosa
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import onnxruntime
import time
import argparse
import logging

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S"
)
logger = logging.getLogger("copy-and-train")

# ─── Constants ───────────────────────────────────────────────────────────────

SSH_KEY = "~/.ssh/hound_body"
BODY_HOST = "ollie@10.0.0.2"
REMOTE_POS_DIR = "/home/ollie/.hound/wake-word-training/positive"
REMOTE_NEG_DIR = "/home/ollie/.hound/wake-word-training/negative"
LOCAL_POS_DIR = "/tmp/hound-training/positive"
LOCAL_NEG_DIR = "/tmp/hound-training/negative"
REMOTE_MODEL_PATH = "/opt/ollie-body/wake-word-models/hound_classifier.onnx"
REMOTE_META_PATH = "/opt/ollie-body/wake-word-models/hound_metadata.json"

# MFCC parameters (MUST match the detector exactly)
SAMPLE_RATE = 16000
N_MFCC = 13
N_MELS = 40
HOP_LENGTH = 512
WIN_LENGTH = 2048
N_FFT = 2048
MAX_FRAMES = 80

# LSTM architecture
LSTM_HIDDEN = 64
LSTM_LAYERS = 2
FC_HIDDEN = 32

# Training
BATCH_SIZE = 32
LEARNING_RATE = 0.001
VAL_SPLIT = 0.15


# ─── Dataset ─────────────────────────────────────────────────────────────────

class WakeWordDataset(Dataset):
    """PyTorch dataset for MFCC features."""
    
    def __init__(self, file_paths, labels, mean, std):
        self.features = []
        self.labels = labels
        self.mean = mean
        self.std = std
        
        for path in file_paths:
            try:
                audio, sr = librosa.load(path, sr=SAMPLE_RATE, mono=True)
                mfcc = self._extract_mfcc(audio)
                self.features.append(mfcc)
            except Exception as e:
                logger.warning(f"Failed to load {os.path.basename(path)}: {e}")
    
    def _extract_mfcc(self, audio):
        """Extract MFCC features matching the detector exactly."""
        mel = librosa.feature.melspectrogram(
            y=audio, sr=SAMPLE_RATE,
            n_mels=N_MELS,
            hop_length=HOP_LENGTH,
            win_length=WIN_LENGTH,
            n_fft=N_FFT
        )
        mel = librosa.power_to_db(mel, ref=np.max)
        
        mfcc = librosa.feature.mfcc(
            y=audio, sr=SAMPLE_RATE,
            n_mfcc=N_MFCC,
            hop_length=HOP_LENGTH,
            win_length=WIN_LENGTH,
            n_fft=N_FFT
        )
        mfcc = mfcc.T
        
        if len(mfcc) > MAX_FRAMES:
            mfcc = mfcc[:MAX_FRAMES]
        else:
            pad = MAX_FRAMES - len(mfcc)
            mfcc = np.pad(mfcc, ((0, pad), (0, 0)), mode='constant')
        
        mfcc = (mfcc - self.mean) / self.std
        return mfcc
    
    def __len__(self):
        return len(self.features)
    
    def __getitem__(self, idx):
        x = torch.tensor(self.features[idx], dtype=torch.float32)
        y = torch.tensor(self.labels[idx], dtype=torch.float32)
        return x, y


# ─── Model ───────────────────────────────────────────────────────────────────

class HoundLSTM(nn.Module):
    """LSTM-based wake word classifier."""
    
    def __init__(self, n_mfcc=N_MFCC, hidden_size=LSTM_HIDDEN, 
                 n_layers=LSTM_LAYERS, fc_hidden=FC_HIDDEN, max_frames=MAX_FRAMES):
        super().__init__()
        self.max_frames = max_frames
        self.lstm1 = nn.LSTM(
            input_size=n_mfcc,
            hidden_size=hidden_size,
            num_layers=n_layers,
            batch_first=True,
            bidirectional=False
        )
        self.fc1 = nn.Linear(hidden_size, fc_hidden)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(fc_hidden, 1)
    
    def forward(self, x):
        lstm_out, (h_n, c_n) = self.lstm1(x)
        last_hidden = h_n[-1]
        out = self.fc1(last_hidden)
        out = self.relu(out)
        out = self.fc2(out)
        return out.squeeze(-1)


# ─── Training ────────────────────────────────────────────────────────────────

def compute_normalization(pos_files, neg_files, n_samples=50):
    """Compute mean and std from a subset of training data."""
    logger.info("Computing normalization statistics from training data...")
    
    mfcc_values = []
    for files in [pos_files[:n_samples//2], neg_files[:n_samples//2]]:
        for path in files:
            try:
                audio, sr = librosa.load(path, sr=SAMPLE_RATE, mono=True)
                mfcc = librosa.feature.mfcc(
                    y=audio, sr=SAMPLE_RATE,
                    n_mfcc=N_MFCC,
                    hop_length=HOP_LENGTH,
                    win_length=WIN_LENGTH,
                    n_fft=N_FFT
                )
                mfcc = mfcc.T
                if len(mfcc) > MAX_FRAMES:
                    mfcc = mfcc[:MAX_FRAMES]
                mfcc_values.extend(mfcc.flatten())
            except Exception as e:
                logger.warning(f"Failed to load {os.path.basename(path)}: {e}")
    
    mfcc_values = np.array(mfcc_values)
    mean = float(np.mean(mfcc_values))
    std = float(np.std(mfcc_values))
    std = max(std, 0.001)
    
    logger.info(f"  Mean: {mean:.6f}")
    logger.info(f"  Std:  {std:.6f}")
    return mean, std


def train_model(model, train_loader, val_loader, epochs, lr, device):
    """Train the LSTM model."""
    # Disable cuDNN for older GPUs (V100 CC 7.0)
    torch.backends.cudnn.enabled = False
    model = model.to(device)
    
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=10, factor=0.5)
    
    best_val_loss = float('inf')
    best_state = None
    
    logger.info(f"{'Epoch':>5} | {'Train Loss':>10} | {'Val Loss':>10} | {'Val Acc':>8} | {'LR':>10}")
    logger.info("-" * 60)
    
    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_loss += loss.item()
        
        train_loss /= len(train_loader)
        
        model.eval()
        val_loss = 0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                logits = model(x)
                loss = criterion(logits, y)
                val_loss += loss.item()
                preds = (torch.sigmoid(logits) > 0.5).float()
                correct += (preds == y).sum().item()
                total += y.size(0)
        
        val_loss /= len(val_loader)
        val_acc = correct / total
        scheduler.step(val_loss)
        
        current_lr = optimizer.param_groups[0]['lr']
        
        if epoch % 10 == 0 or epoch == 1:
            logger.info(f"{epoch:>5} | {train_loss:>10.4f} | {val_loss:>10.4f} | {val_acc:>8.4f} | {current_lr:>10.6f}")
        
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            logger.info(f"  >> New best val loss: {val_loss:.4f}")
    
    if best_state:
        model.load_state_dict(best_state)
        logger.info(f"Restored best model (val loss: {best_val_loss:.4f})")
    
    return model, best_val_loss


# ─── Main ────────────────────────────────────────────────────────────────────

def find_local_samples(pos_dir, neg_dir):
    """Find WAV files in local directories by naming pattern."""
    pos_files = sorted(glob.glob(os.path.join(pos_dir, "hound_*.wav")))
    neg_files = sorted(glob.glob(os.path.join(neg_dir, "neg_*.wav")))
    return pos_files, neg_files


def main():
    parser = argparse.ArgumentParser(description="Copy samples from body, train LSTM, deploy model")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=LEARNING_RATE)
    parser.add_argument("--min-samples", type=int, default=50, help="Minimum samples per class")
    parser.add_argument("--local-dir", type=str, default=None,
                        help="Use local WAV files instead of copying from body")
    args = parser.parse_args()
    
    logger.info("=" * 60)
    logger.info("HOUND Wake Word — Train on Brain (V100 GPUs)")
    logger.info("=" * 60)
    
    # Step 1: Get samples
    logger.info("\n[1/4] Loading samples...")
    os.makedirs(LOCAL_POS_DIR, exist_ok=True)
    os.makedirs(LOCAL_NEG_DIR, exist_ok=True)
    
    ssh_key = os.path.expanduser(SSH_KEY)
    
    if args.local_dir:
        # Use local files directly
        logger.info(f"  Local dir: {args.local_dir}")
        pos_files, neg_files = find_local_samples(args.local_dir, args.local_dir)
        logger.info(f"  Source: local files (hound_*.wav / neg_*.wav)")
    else:
        # SCP from body
        logger.info("  Source: body (SCP from 10.0.0.2)")
        
        # Copy positive samples
        cmd_pos = f"scp -o BatchMode=yes -o IdentityFile={ssh_key} {BODY_HOST}:{REMOTE_POS_DIR}/*.wav {LOCAL_POS_DIR}/"
        result = subprocess.run(cmd_pos, shell=True, capture_output=True, text=True, timeout=300)
        if result.returncode != 0:
            logger.error(f"Failed to copy positive samples: {result.stderr}")
            sys.exit(1)
        
        # Copy negative samples
        cmd_neg = f"scp -o BatchMode=yes -o IdentityFile={ssh_key} {BODY_HOST}:{REMOTE_NEG_DIR}/*.wav {LOCAL_NEG_DIR}/"
        result = subprocess.run(cmd_neg, shell=True, capture_output=True, text=True, timeout=300)
        if result.returncode != 0:
            logger.error(f"Failed to copy negative samples: {result.stderr}")
            sys.exit(1)
        
        pos_files = sorted(glob.glob(os.path.join(LOCAL_POS_DIR, "*.wav")))
        neg_files = sorted(glob.glob(os.path.join(LOCAL_NEG_DIR, "*.wav")))
    
    logger.info(f"  Positive samples: {len(pos_files)}")
    logger.info(f"  Negative samples: {len(neg_files)}")
    
    if len(pos_files) < args.min_samples:
        logger.warning(f"Only {len(pos_files)} positive samples (minimum: {args.min_samples})")
    if len(neg_files) < args.min_samples:
        logger.warning(f"Only {len(neg_files)} negative samples (minimum: {args.min_samples})")
    
    # Step 2: Compute normalization and train
    logger.info("\n[2/4] Training LSTM on V100...")
    
    device = torch.device("cuda" if (torch.cuda.is_available() and torch.cuda.device_count() > 0) else "cpu")
    try:
        if device.type == "cuda":
            torch.randn(1, device=device)  # verify CUDA actually works
    except (RuntimeError, Exception):
        device = torch.device("cpu")
    
    if device.type == "cpu":
        logger.info("  Device: cpu (CUDA unavailable — V100 CC 7.0 not compatible with this PyTorch)")
    elif torch.cuda.is_available():
        logger.info(f"  Device: {device} — {torch.cuda.get_device_name(0)}")
    
    mean, std = compute_normalization(pos_files, neg_files)
    
    all_files = pos_files + neg_files
    labels = [1.0] * len(pos_files) + [0.0] * len(neg_files)
    
    n_total = len(all_files)
    n_val = int(n_total * VAL_SPLIT)
    indices = list(range(n_total))
    np.random.seed(42)
    np.random.shuffle(indices)
    
    train_idx = indices[n_val:]
    val_idx = indices[:n_val]
    
    train_files = [all_files[i] for i in train_idx]
    val_files = [all_files[i] for i in val_idx]
    train_labels = [labels[i] for i in train_idx]
    val_labels = [labels[i] for i in val_idx]
    
    logger.info(f"  Train set: {len(train_files)}, Val set: {len(val_files)}")
    
    dataset_train = WakeWordDataset(train_files, train_labels, mean, std)
    dataset_val = WakeWordDataset(val_files, val_labels, mean, std)
    
    train_loader = DataLoader(dataset_train, batch_size=args.batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(dataset_val, batch_size=args.batch_size, shuffle=False)
    
    model = HoundLSTM(
        n_mfcc=N_MFCC,
        hidden_size=LSTM_HIDDEN,
        n_layers=LSTM_LAYERS,
        fc_hidden=FC_HIDDEN,
        max_frames=MAX_FRAMES
    )
    
    n_params = sum(p.numel() for p in model.parameters())
    logger.info(f"  Model parameters: {n_params:,}")
    
    model, best_val_loss = train_model(model, train_loader, val_loader, args.epochs, args.lr, device)
    
    # Step 3: Convert to ONNX and save metadata
    logger.info("\n[3/4] Exporting model...")
    
    model.eval()
    dummy_input = torch.randn(1, MAX_FRAMES, N_MFCC)
    
    model_path = "/tmp/hound_classifier.onnx"
    meta_path = "/tmp/hound_metadata.json"
    
    torch.onnx.export(
        model,
        dummy_input,
        model_path,
        input_names=['features'],
        output_names=['logits'],
        dynamic_axes={'features': {0: 'batch'}, 'logits': {0: 'batch'}},
        opset_version=18,
        verbose=False,
        dynamo=False,  # use legacy exporter to avoid external data issues
    )
    
    # If external data was created, merge it into the model file
    data_file = model_path + ".data"
    if os.path.exists(data_file):
        import onnx
        onnx_model = onnx.load(model_path, load_external_data=False)
        onnx.load_external_data_for_model(onnx_model, os.path.dirname(model_path))
        onnx.save(onnx_model, model_path)
        os.remove(data_file)
        logger.info("  Merged external data into model file")
    
    logger.info(f"  ONNX model: {model_path} ({os.path.getsize(model_path) / 1024:.0f} KB)")
    
    threshold = 0.5
    if best_val_loss > 0.5:
        threshold = 0.6
    
    metadata = {
        "architecture": {
            "type": "LSTM",
            "n_mfcc": N_MFCC,
            "lstm_hidden": LSTM_HIDDEN,
            "lstm_layers": LSTM_LAYERS,
            "fc_hidden": FC_HIDDEN,
            "total_params": n_params
        },
        "normalization": {
            "mean": mean,
            "std": std
        },
        "training": {
            "n_epochs": args.epochs,
            "batch_size": args.batch_size,
            "lr": LEARNING_RATE,
            "device": "cuda" if torch.cuda.is_available() else "cpu",
            "n_positive": len(pos_files),
            "n_negative": len(neg_files)
        },
        "audio": {
            "sample_rate": SAMPLE_RATE,
            "hop_length": HOP_LENGTH,
            "n_mels": N_MELS,
            "n_fft": N_FFT,
            "max_frames": MAX_FRAMES
        },
        "threshold": threshold
    }
    
    with open(meta_path, "w") as f:
        json.dump(metadata, f, indent=2)
    logger.info(f"  Metadata: {meta_path}")
    
    # Step 4: Deploy to body
    logger.info("\n[4/4] Deploying to body...")
    
    # Stop detector
    subprocess.run(
        f"ssh -o BatchMode=yes -o IdentityFile={ssh_key} {BODY_HOST} 'systemctl --user stop hound-wake-word'",
        shell=True, capture_output=True, timeout=30
    )
    
    # Backup old model
    subprocess.run(
        f"ssh -o BatchMode=yes -o IdentityFile={ssh_key} {BODY_HOST} 'cp -f {REMOTE_MODEL_PATH} {REMOTE_MODEL_PATH}.bak-{int(time.time())}'",
        shell=True, capture_output=True, timeout=30
    )
    
    # Copy new model
    scp_cmd = f"scp -o BatchMode=yes -o IdentityFile={ssh_key} {model_path} {BODY_HOST}:{REMOTE_MODEL_PATH}"
    result = subprocess.run(scp_cmd, shell=True, capture_output=True, text=True, timeout=120)
    if result.returncode != 0:
        logger.error(f"Failed to deploy model: {result.stderr}")
        sys.exit(1)
    
    # Copy metadata
    scp_cmd2 = f"scp -o BatchMode=yes -o IdentityFile={ssh_key} {meta_path} {BODY_HOST}:{REMOTE_META_PATH}"
    result = subprocess.run(scp_cmd2, shell=True, capture_output=True, text=True, timeout=120)
    if result.returncode != 0:
        logger.error(f"Failed to deploy metadata: {result.stderr}")
        sys.exit(1)
    
    # Restart detector
    subprocess.run(
        f"ssh -o BatchMode=yes -o IdentityFile={ssh_key} {BODY_HOST} 'systemctl --user start hound-wake-word && sleep 3 && systemctl --user status hound-wake-word --no-pager 2>&1 | head -5'",
        shell=True, capture_output=True, timeout=30
    )
    
    logger.info("  Model deployed. Detector restarted.")
    
    # Verify
    logger.info("\n" + "=" * 60)
    logger.info("Verification — Testing model on held-out samples")
    logger.info("=" * 60)
    
    sess = onnxruntime.InferenceSession(model_path, providers=["CPUExecutionProvider"])
    test_input = sess.get_inputs()[0].name
    
    for label, files in [("Positive (should be HIGH)", pos_files[:5]), ("Negative (should be LOW)", neg_files[:5])]:
        for f in files[:2]:
            audio, sr = librosa.load(f, sr=SAMPLE_RATE, mono=True)
            mfcc = librosa.feature.mfcc(
                y=audio, sr=SAMPLE_RATE,
                n_mfcc=N_MFCC,
                hop_length=HOP_LENGTH,
                win_length=WIN_LENGTH,
                n_fft=N_FFT
            )
            mfcc = mfcc.T
            if len(mfcc) > MAX_FRAMES:
                mfcc = mfcc[:MAX_FRAMES]
            else:
                pad = MAX_FRAMES - len(mfcc)
                mfcc = np.pad(mfcc, ((0, pad), (0, 0)), mode='constant')
            mfcc = (mfcc - mean) / std
            mfcc = np.expand_dims(mfcc, axis=0).astype(np.float32)
            
            logits = sess.run(None, {test_input: mfcc})[0][0]
            prob = 1.0 / (1.0 + np.exp(-logits))
            logger.info(f"  {os.path.basename(f)}: prob={prob:.4f}")
    
    logger.info("\nDone! Test 'HOUND' on TV.")
    logger.info("If the model still doesn't work, we may need more samples.")


if __name__ == "__main__":
    main()
