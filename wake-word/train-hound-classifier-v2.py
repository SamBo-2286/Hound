#!/usr/bin/env python3
"""
HOUND Wake Word — MFCC + Tiny LSTM Binary Classifier (fixed training pipeline)

Fixed issues from previous version:
1. Model too big for small dataset — reduced to ~5K params
2. No data augmentation — added pitch shift and speed perturbation
3. 80-frame cap truncating 3s audio — increased to 128 frames (~4s)
4. Training on all data masquerading as test — proper 70/15/15 split

Usage:
  python3 train-hound-classifier-v2.py <positive_dir> <negative_dir> [output_dir]
"""

import os
import sys
import json
import glob
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import librosa
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_curve, auc
import argparse
import soundfile as sf

# ─── Configuration ───────────────────────────────────────────────────────────

class Config:
    # Audio processing
    sample_rate = 16000
    n_mfcc = 13
    n_mels = 40
    hop_length = 512
    win_length = 2048
    n_fft = 2048
    
    # Max frames increased from 80 to 128 to capture more of 3s audio
    max_frames = 128       # ~4s at hop=512
    n_features = 13
    
    # Model architecture — reduced from 55K to ~5K params
    lstm_hidden = 16       # was 64
    lstm_layers = 1        # was 2
    lstm_dropout = 0.0     # was 0.3 — no dropout with tiny dataset
    fc_hidden = 8          # was 32
    
    # Training
    batch_size = 8         # was 16 — smaller for tiny dataset
    epochs = 150           # was 100
    lr = 0.003             # was 0.001 — faster convergence
    weight_decay = 1e-3    # was 1e-4 — stronger regularization
    early_stop_patience = 30  # was 15
    
    # Data split — 70/15/15 for better generalization measurement
    val_split = 0.15
    test_split = 0.15
    
    # Data augmentation
    n_augment_per_sample = 2  # 2x augmentation per sample
    pitch_shift_max_semitones = 3
    speed_perturb_factors = [0.9, 1.1]  # speed up/slow down
    
    device = "cuda" if torch.cuda.is_available() else "cpu"


# ─── Data Augmentation ──────────────────────────────────────────────────────

def augment_audio(audio, sr, config):
    """Apply random augmentation to audio. Returns augmented version."""
    augments = []
    
    for _ in range(config.n_augment_per_sample):
        # Random pitch shift
        semitones = np.random.uniform(-config.pitch_shift_max_semitones, 
                                       config.pitch_shift_max_semitones)
        if abs(semitones) > 0.1:
            audio_aug = librosa.effects.pitch_shift(audio, sr=sr, n_steps=semitones)
        else:
            audio_aug = audio.copy()
        
        # Random speed perturbation
        factor = np.random.choice(config.speed_perturb_factors)
        audio_aug = librosa.effects.time_stretch(audio_aug, rate=factor)
        
        # Add slight noise
        noise_level = np.random.uniform(0.0001, 0.005)
        noise = np.random.randn(len(audio_aug)) * noise_level
        audio_aug = audio_aug + noise
        
        augments.append(audio_aug)
    
    return augments


# ─── Dataset ─────────────────────────────────────────────────────────────────

class WakeWordDatasetV2(Dataset):
    """Dataset with optional data augmentation."""
    
    def __init__(self, file_list, labels, config, augment=False, seed=None):
        self.files = file_list
        self.labels = labels
        self.config = config
        self.augment = augment
        self.rng = np.random.RandomState(seed)
        
        # Pre-compute MFCC features (with augmentation)
        self.features = []
        self.labels_expanded = []
        self.valid = []
        
        for idx, (f, label) in enumerate(zip(file_list, labels)):
            try:
                audio, sr = librosa.load(f, sr=config.sample_rate, mono=True)
                
                # Add original + augmented versions
                audio_list = [audio]
                if augment:
                    audio_list.extend(augment_audio(audio, sr, config))
                
                for aug_audio in audio_list:
                    # Compute MFCC
                    mel = librosa.feature.melspectrogram(
                        y=aug_audio, sr=sr,
                        n_mels=config.n_mels,
                        hop_length=config.hop_length,
                        win_length=config.win_length,
                        n_fft=config.n_fft
                    )
                    mel = librosa.power_to_db(mel, ref=np.max)
                    
                    mfcc = librosa.feature.mfcc(
                        y=aug_audio, sr=sr,
                        n_mfcc=config.n_mfcc,
                        hop_length=config.hop_length,
                        win_length=config.win_length,
                        n_fft=config.n_fft
                    )
                    
                    mfcc = mfcc.T
                    
                    # Truncate or pad to fixed length
                    if len(mfcc) > config.max_frames:
                        mfcc = mfcc[:config.max_frames]
                    else:
                        pad = config.max_frames - len(mfcc)
                        mfcc = np.pad(mfcc, ((0, pad), (0, 0)), mode='constant')
                    
                    self.features.append(mfcc)
                    self.labels_expanded.append(label)
                    self.valid.append(True)
                    
            except Exception as e:
                print(f"  WARNING: Skipping {f}: {e}")
                self.valid.append(False)
    
    def __len__(self):
        return len(self.labels_expanded)
    
    def __getitem__(self, idx):
        if not self.valid[idx]:
            return (
                torch.zeros((self.config.max_frames, self.config.n_features)),
                torch.tensor(self.labels_expanded[idx], dtype=torch.float32),
                torch.tensor(0)
            )
        
        feat = self.features[idx].astype(np.float32)
        return (
            torch.from_numpy(feat),
            torch.tensor(self.labels_expanded[idx], dtype=torch.float32),
            torch.tensor(1)
        )


# ─── Model ───────────────────────────────────────────────────────────────────

class HoundClassifierV2(nn.Module):
    """Tiny LSTM-based binary classifier for wake word detection."""
    
    def __init__(self, config):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=config.n_features,
            hidden_size=config.lstm_hidden,
            num_layers=config.lstm_layers,
            batch_first=True,
            dropout=0.0  # no dropout with tiny dataset
        )
        # Use average pooling instead of last-frame — more robust
        self.fc = nn.Sequential(
            nn.Linear(config.lstm_hidden, config.fc_hidden),
            nn.ReLU(),
            nn.Linear(config.fc_hidden, 1)
        )
    
    def forward(self, x):
        # LSTM
        lstm_out, _ = self.lstm(x)  # (batch, frames, hidden)
        
        # Average pool over frames (more robust than last-frame)
        out = lstm_out.mean(dim=1)  # (batch, hidden)
        
        logits = self.fc(out)
        return logits.squeeze(-1)


# ─── Training ────────────────────────────────────────────────────────────────

def compute_dataset_norm(dataset):
    """Compute mean/std across all valid features."""
    all_features = []
    for i in range(len(dataset)):
        if dataset.valid[i]:
            all_features.append(dataset.features[i].flatten())
    
    all_features = np.concatenate(all_features)
    mean = all_features.mean()
    std = all_features.std() + 1e-8
    return mean, std


def train_model(model, train_loader, val_loader, config):
    """Train with early stopping."""
    device = config.device if torch.cuda.is_available() else "cpu"
    model = model.to(device)
    criterion = nn.BCEWithLogitsLoss().to(device)
    
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.lr,
        weight_decay=config.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=20, T_mult=2
    )
    
    best_val_loss = float('inf')
    best_state = None
    patience_counter = 0
    
    history = {
        "train_loss": [], "train_acc": [],
        "val_loss": [], "val_acc": [], "val_f1": [], "val_auc": [],
        "lr": []
    }
    
    for epoch in range(config.epochs):
        # ── Train ──
        model.train()
        train_loss = 0
        train_preds = []
        train_labels = []
        
        for features, labels, masks in train_loader:
            features = features.to(device)
            labels = labels.to(device)
            
            logits = model(features)
            loss = criterion(logits, labels)
            
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            train_loss += loss.item() * features.size(0)
            probs = torch.sigmoid(logits).detach().cpu().numpy()
            train_preds.extend((probs > 0.5).astype(float))
            train_labels.extend(labels.detach().cpu().numpy())
        
        scheduler.step()
        
        # ── Validate ──
        model.eval()
        val_loss = 0
        val_preds = []
        val_labels = []
        val_probs = []
        
        with torch.no_grad():
            for features, labels, masks in val_loader:
                features = features.to(device)
                labels = labels.to(device)
                logits = model(features)
                loss = criterion(logits, labels)
                
                val_loss += loss.item() * features.size(0)
                probs = torch.sigmoid(logits).detach().cpu().numpy()
                val_preds.extend((probs > 0.5).astype(float))
                val_labels.extend(labels.detach().cpu().numpy())
                val_probs.extend(probs)
        
        # Metrics
        train_loss /= len(train_loader.dataset)
        val_loss /= len(val_loader.dataset)
        train_acc = accuracy_score(train_labels, train_preds)
        val_acc = accuracy_score(val_labels, val_preds)
        val_f1 = f1_score(val_labels, val_preds, zero_division=0)
        fpr, tpr, _ = roc_curve(val_labels, val_probs)
        val_auc = auc(fpr, tpr)
        
        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        history["val_f1"].append(val_f1)
        history["val_auc"].append(val_auc)
        history["lr"].append(scheduler.get_last_lr()[0])
        
        print(f"  Epoch {epoch+1:3d}/{config.epochs} | "
              f"Train Loss: {train_loss:.4f} Acc: {train_acc:.3f} | "
              f"Val Loss: {val_loss:.4f} Acc: {val_acc:.3f} F1: {val_f1:.3f} AUC: {val_auc:.3f} | "
              f"LR: {scheduler.get_last_lr()[0]:.6f}")
        
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= config.early_stop_patience:
                print(f"  Early stopping at epoch {epoch+1}")
                break
    
    if best_state is not None:
        model.load_state_dict(best_state)
    
    return model, history


def find_threshold(model, loader, device, steps=100):
    """Find optimal threshold using validation set."""
    model.eval()
    all_labels = []
    all_probs = []
    
    with torch.no_grad():
        for features, labels, masks in loader:
            features = features.to(device)
            logits = model(features)
            probs = torch.sigmoid(logits).detach().cpu().numpy()
            all_probs.extend(probs)
            all_labels.extend(labels.detach().numpy())
    
    all_probs = np.array(all_probs)
    all_labels = np.array(all_labels)
    
    best_f1 = 0
    best_threshold = 0.5
    for t in np.linspace(0.05, 0.95, steps):
        preds = (all_probs > t).astype(float)
        f1 = f1_score(all_labels, preds, zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_threshold = t
    
    return best_threshold, best_f1


# ─── Main ────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Train HOUND wake word classifier v2")
    parser.add_argument("positive_dir", help="Directory with hound_*.wav files")
    parser.add_argument("negative_dir", help="Directory with negative audio files")
    parser.add_argument("output_dir", nargs="?", default=".", help="Output directory")
    args = parser.parse_args()
    
    os.makedirs(args.output_dir, exist_ok=True)
    print("=" * 60)
    print("HOUND Wake Word Classifier v2 (fixed pipeline)")
    print("=" * 60)
    print(f"  Device: {Config.device}")
    print(f"  Positive samples: {len(glob.glob(os.path.join(args.positive_dir, 'hound_*.wav')))}")
    print(f"  Negative samples: {len(glob.glob(os.path.join(args.negative_dir, 'neg_*.wav')))}")
    print(f"  Max frames: {Config.max_frames} (was 80)")
    print(f"  LSTM hidden: {Config.lstm_hidden} (was 64)")
    print(f"  LSTM layers: {Config.lstm_layers} (was 2)")
    print(f"  FC hidden: {Config.fc_hidden} (was 32)")
    print(f"  Data augmentation: {Config.n_augment_per_sample}x per sample")
    print(f"  Augmented samples: ~{len(glob.glob(os.path.join(args.positive_dir, 'hound_*.wav'))) * (1 + Config.n_augment_per_sample) + len(glob.glob(os.path.join(args.negative_dir, 'neg_*.wav'))) * (1 + Config.n_augment_per_sample)}")
    print()
    
    # Load files
    pos_files = sorted(glob.glob(os.path.join(args.positive_dir, "hound_*.wav")))
    neg_files = sorted(glob.glob(os.path.join(args.negative_dir, "neg_*.wav")))
    
    if not pos_files:
        print(f"ERROR: No positive samples found")
        sys.exit(1)
    if not neg_files:
        print(f"ERROR: No negative samples found")
        sys.exit(1)
    
    # Create dataset with augmentation for training
    all_files = pos_files + neg_files
    all_labels = [1] * len(pos_files) + [0] * len(neg_files)
    
    # Use fixed seed for reproducibility
    rng = np.random.RandomState(42)
    indices = rng.permutation(len(all_files))
    all_files = [all_files[i] for i in indices]
    all_labels = [all_labels[i] for i in indices]
    
    n_total = len(all_labels)
    n_val = int(n_total * Config.val_split)
    n_test = int(n_total * Config.test_split)
    n_train = n_total - n_val - n_test
    
    print(f"  Split: Train={n_train}, Val={n_val}, Test={n_test}")
    print()
    
    # Create datasets — train with augmentation, val/test without
    train_dataset = WakeWordDatasetV2(
        all_files[:n_train], all_labels[:n_train], Config, augment=True, seed=42
    )
    val_dataset = WakeWordDatasetV2(
        all_files[n_train:n_train+n_val], all_labels[n_train:n_train+n_val], Config, augment=False
    )
    test_dataset = WakeWordDatasetV2(
        all_files[n_train+n_val:], all_labels[n_train+n_val:], Config, augment=False
    )
    
    print(f"  Train size (augmented): {len(train_dataset)}")
    print(f"  Val size: {len(val_dataset)}")
    print(f"  Test size: {len(test_dataset)}")
    print()
    
    # Compute normalization on combined valid features
    combined = WakeWordDatasetV2(all_files, all_labels, Config, augment=False)
    print("  Computing feature normalization...")
    mean, std = compute_dataset_norm(combined)
    print(f"    Mean: {mean:.6f}, Std: {std:.6f}")
    
    # Apply normalization to all datasets
    for ds in [train_dataset, val_dataset, test_dataset]:
        for i in range(len(ds)):
            if ds.valid[i]:
                ds.features[i] = (ds.features[i] - mean) / std
    
    # Dataloaders
    train_loader = DataLoader(train_dataset, batch_size=Config.batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_dataset, batch_size=Config.batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=Config.batch_size, shuffle=False)
    
    # Build model
    print()
    print("  Building model...")
    model = HoundClassifierV2(Config)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"    Parameters: {total_params:,} (was 55,617)")
    print(f"    Architecture: LSTM({Config.lstm_layers}L, hidden={Config.lstm_hidden}) → FC({Config.fc_hidden}) → binary")
    print()
    
    # Train
    print("  Training...")
    model, history = train_model(model, train_loader, val_loader, Config)
    print()
    
    # Find threshold on validation set
    print("  Optimizing threshold...")
    device = str(next(model.parameters()).device)
    threshold, best_f1 = find_threshold(model, val_loader, device)
    print(f"    Optimal threshold: {threshold:.3f} (Val F1: {best_f1:.3f})")
    
    # Test evaluation
    print()
    print("  Evaluating on TEST set...")
    model.eval()
    test_labels = []
    test_probs = []
    
    with torch.no_grad():
        for features, labels, masks in test_loader:
            features = features.to(device)
            logits = model(features)
            probs = torch.sigmoid(logits).detach().cpu().numpy()
            test_probs.extend(probs)
            test_labels.extend(labels.detach().numpy())
    
    test_probs = np.array(test_probs)
    test_labels = np.array(test_labels)
    test_preds = (test_probs > threshold).astype(float)
    
    test_acc = accuracy_score(test_labels, test_preds)
    test_precision = precision_score(test_labels, test_preds, zero_division=0)
    test_recall = recall_score(test_labels, test_preds, zero_division=0)
    test_f1 = f1_score(test_labels, test_preds, zero_division=0)
    fpr, tpr, _ = roc_curve(test_labels, test_probs)
    test_auc = auc(fpr, tpr)
    
    print(f"    Accuracy:  {test_acc:.3f}")
    print(f"    Precision: {test_precision:.3f}")
    print(f"    Recall:    {test_recall:.3f}")
    print(f"    F1:        {test_f1:.3f}")
    print(f"    AUC:       {test_auc:.3f}")
    
    # Per-class breakdown
    neg_indices = [i for i, l in enumerate(test_labels) if l == 0]
    pos_indices = [i for i, l in enumerate(test_labels) if l == 1]
    if len(neg_indices) > 0:
        neg_fp = sum(1 for i in neg_indices if test_preds[i] == 1)
        print(f"    False positives: {neg_fp}/{len(neg_indices)} ({neg_fp/max(len(neg_indices),1)*100:.0f}%)")
    if len(pos_indices) > 0:
        pos_fn = sum(1 for i in pos_indices if test_preds[i] == 0)
        print(f"    False negatives: {pos_fn}/{len(pos_indices)} ({pos_fn/max(len(pos_indices),1)*100:.0f}%)")
    
    # Save model
    print()
    print("  Saving model...")
    
    # Export on CPU
    model.cpu()
    dummy_input = torch.zeros(1, Config.max_frames, Config.n_mfcc)
    
    torch.onnx.export(
        model,
        dummy_input,
        os.path.join(args.output_dir, "hound_classifier.onnx"),
        input_names=["features"],
        output_names=["logits"],
        opset_version=13,
        dynamic_axes={
            "features": {0: "batch", 1: "frames"},
            "logits": {0: "batch"},
        }
    )
    
    model_size = os.path.getsize(os.path.join(args.output_dir, "hound_classifier.onnx"))
    print(f"    ONNX model: {model_size / 1024:.1f} KB")
    
    # Save metadata
    metadata = {
        "architecture": {
            "type": "LSTM",
            "n_mfcc": Config.n_mfcc,
            "lstm_hidden": Config.lstm_hidden,
            "lstm_layers": Config.lstm_layers,
            "fc_hidden": Config.fc_hidden,
            "total_params": total_params,
            "pooling": "average",  # note: average pooling, not last-frame
        },
        "normalization": {
            "mean": float(mean),
            "std": float(std),
        },
        "training": {
            "n_epochs": Config.epochs,
            "batch_size": Config.batch_size,
            "lr": Config.lr,
            "device": Config.device,
            "n_positive": len(pos_files),
            "n_negative": len(neg_files),
            "n_train_raw": n_train,
            "n_val_raw": n_val,
            "n_test_raw": n_test,
            "n_train_augmented": len(train_dataset),
            "augmentation": f"pitch_shift±{Config.pitch_shift_max_semitones}st, speed_0.9x/1.1x, noise",
        },
        "audio": {
            "sample_rate": Config.sample_rate,
            "hop_length": Config.hop_length,
            "n_mels": Config.n_mels,
            "n_fft": Config.n_fft,
            "max_frames": Config.max_frames,
        },
        "threshold": float(threshold),
    }
    
    with open(os.path.join(args.output_dir, "hound_metadata.json"), "w") as f:
        json.dump(metadata, f, indent=2)
    print(f"    Metadata: hound_metadata.json")
    
    # Save evaluation report
    with open(os.path.join(args.output_dir, "evaluation_report.txt"), "w") as f:
        f.write("HOUND Wake Word Classifier v2 — Evaluation Report\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"Architecture: LSTM({Config.lstm_layers}L, {Config.lstm_hidden}h) → FC({Config.fc_hidden}) → binary\n")
        f.write(f"Pooling: average over frames\n")
        f.write(f"Parameters: {total_params:,}\n")
        f.write(f"Device: {Config.device}\n")
        f.write(f"Threshold: {threshold:.3f}\n\n")
        f.write("Training Data:\n")
        f.write(f"  Positive (HOUND):  {len(pos_files)} raw samples\n")
        f.write(f"  Negative (other):  {len(neg_files)} raw samples\n")
        f.write(f"  Split: {n_train} train / {n_val} val / {n_test} test\n")
        f.write(f"  Augmentation: {Config.n_augment_per_sample}x per sample\n")
        f.write(f"  Train size (augmented): {len(train_dataset)}\n\n")
        f.write("TEST Set Results:\n")
        f.write(f"  Accuracy:  {test_acc:.3f}\n")
        f.write(f"  Precision: {test_precision:.3f}\n")
        f.write(f"  Recall:    {test_recall:.3f}\n")
        f.write(f"  F1:        {test_f1:.3f}\n")
        f.write(f"  AUC:       {test_auc:.3f}\n")
        if len(neg_indices) > 0:
            neg_fp = sum(1 for i in neg_indices if test_preds[i] == 1)
            f.write(f"  False positive rate: {neg_fp}/{len(neg_indices)} ({neg_fp/max(len(neg_indices),1)*100:.0f}%)\n")
        if len(pos_indices) > 0:
            pos_fn = sum(1 for i in pos_indices if test_preds[i] == 0)
            f.write(f"  False negative rate: {pos_fn}/{len(pos_indices)} ({pos_fn/max(len(pos_indices),1)*100:.0f}%)\n")
        best_epoch = np.argmin(history["val_loss"])
        f.write(f"\nBest epoch: {best_epoch + 1}\n")
        f.write(f"  Val Loss:   {history['val_loss'][best_epoch]:.4f}\n")
        f.write(f"  Val Acc:    {history['val_acc'][best_epoch]:.3f}\n")
        f.write(f"  Val F1:     {history['val_f1'][best_epoch]:.3f}\n")
        f.write(f"  Val AUC:    {history['val_auc'][best_epoch]:.3f}\n")
    print(f"    Report: evaluation_report.txt")
    
    print()
    print("=" * 60)
    print(f"  DONE — Model saved to {args.output_dir}/")
    print(f"  Deploy hound_classifier.onnx + hound_metadata.json to body")
    print("=" * 60)


if __name__ == "__main__":
    main()
