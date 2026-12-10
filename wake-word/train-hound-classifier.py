#!/usr/bin/env python3
"""
HOUND Wake Word — MFCC + LSTM Binary Classifier

Training pipeline:
  1. Load positive samples (HOUND) and negative samples (other speech/noise)
  2. Extract MFCC features (13 coefficients × frames)
  3. Normalize features across dataset
  4. Train LSTM binary classifier
  5. Export to ONNX for edge deployment

Usage:
  python3 train-hound-classifier.py <positive_dir> <negative_dir> [output_dir]

Outputs:
  hound_classifier.onnx     — Trained model (CPU inference, ~500KB)
  hound_metadata.json       — Normalization params, threshold, architecture
  evaluation_report.txt     — Accuracy metrics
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

# ─── Configuration ───────────────────────────────────────────────────────────

class Config:
    # Audio processing
    sample_rate = 16000
    n_mfcc = 13
    n_mels = 40          # Mel spectrogram frames before MFCC
    hop_length = 512     # 32ms at 16kHz
    win_length = 2048    # 128ms window
    n_fft = 2048
    
    # Feature normalization
    max_frames = 80      # Truncate/pad to fixed length (~2.5s at hop=512)
    n_features = n_mfcc  # 13 MFCC coefficients
    
    # Model architecture
    lstm_hidden = 64
    lstm_layers = 2
    lstm_dropout = 0.3
    fc_hidden = 32
    
    # Training
    batch_size = 16
    epochs = 100
    lr = 0.001
    weight_decay = 1e-4
    early_stop_patience = 15
    
    # Data
    val_split = 0.2
    test_split = 0.2
    
    # Output
    device = "cuda" if torch.cuda.is_available() else "cpu"


# ─── Dataset ─────────────────────────────────────────────────────────────────

class WakeWordDataset(Dataset):
    """Loads audio files, extracts MFCC features, returns fixed-size tensors."""
    
    def __init__(self, file_list, labels, config, augment=False):
        self.files = file_list
        self.labels = labels
        self.config = config
        self.augment = augment
        
        # Pre-compute MFCC features
        self.features = []
        self.valid = []
        
        for f, label in zip(file_list, labels):
            try:
                audio, sr = librosa.load(f, sr=config.sample_rate, mono=True)
                
                # Compute MFCC
                mel = librosa.feature.melspectrogram(
                    y=audio, sr=sr,
                    n_mels=config.n_mels,
                    hop_length=config.hop_length,
                    win_length=config.win_length,
                    n_fft=config.n_fft
                )
                # Convert to log scale
                mel = librosa.power_to_db(mel, ref=np.max)
                
                # Extract MFCC
                mfcc = librosa.feature.mfcc(
                    y=audio, sr=sr,
                    n_mfcc=config.n_mfcc,
                    hop_length=config.hop_length,
                    win_length=config.win_length,
                    n_fft=config.n_fft
                )
                
                # Transpose: (frames, features)
                mfcc = mfcc.T
                
                # Truncate or pad to fixed length
                if len(mfcc) > config.max_frames:
                    mfcc = mfcc[:config.max_frames]
                else:
                    pad = config.max_frames - len(mfcc)
                    mfcc = np.pad(mfcc, ((0, pad), (0, 0)), mode='constant')
                
                self.features.append(mfcc)
                self.valid.append(True)
                
            except Exception as e:
                print(f"  WARNING: Skipping {f}: {e}")
                self.valid.append(False)
    
    def __len__(self):
        return len(self.labels)
    
    def __getitem__(self, idx):
        if not self.valid[idx]:
            # Return zero tensor as placeholder (masked out)
            return (
                torch.zeros((self.config.max_frames, self.config.n_features)),
                torch.tensor(self.labels[idx], dtype=torch.float32),
                torch.tensor(0)  # mask
            )
        
        feat = self.features[idx].astype(np.float32)
        
        return (
            torch.from_numpy(feat),
            torch.tensor(self.labels[idx], dtype=torch.float32),
            torch.tensor(1)  # valid
        )


# ─── Model ───────────────────────────────────────────────────────────────────

class HoundClassifier(nn.Module):
    """LSTM-based binary classifier for wake word detection."""
    
    def __init__(self, config):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=config.n_features,
            hidden_size=config.lstm_hidden,
            num_layers=config.lstm_layers,
            batch_first=True,
            dropout=config.lstm_dropout
        )
        self.fc = nn.Sequential(
            nn.Linear(config.lstm_hidden, config.fc_hidden),
            nn.ReLU(),
            nn.Dropout(config.lstm_dropout),
            nn.Linear(config.fc_hidden, 1)
        )
    
    def forward(self, x):
        """
        Args:
            x: (batch, frames, features) — normalized MFCC
        Returns:
            logits: (batch,)
        """
        # LSTM
        lstm_out, _ = self.lstm(x)  # (batch, frames, hidden)
        
        # Use last frame as representation for each sample.
        # (samples are all padded/truncated to max_frames, so the last frame
        # is the last actual audio frame for valid samples, or zero for padding.)
        out = lstm_out[:, -1, :]  # (batch, hidden)
        
        logits = self.fc(out)  # (batch, 1)
        return logits.squeeze(-1)


# ─── Training ────────────────────────────────────────────────────────────────

def compute_dataset_norm(dataset):
    """Compute mean/std across all valid features for normalization."""
    all_features = []
    for i in range(len(dataset)):
        if dataset.valid[i]:
            all_features.append(dataset.features[i].flatten())
    
    all_features = np.concatenate(all_features)
    mean = all_features.mean()
    std = all_features.std() + 1e-8
    return mean, std


def train_model(model, train_loader, val_loader, config, metadata):
    """Train the classifier with early stopping."""
    model = model.to(config.device)
    
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.lr,
        weight_decay=config.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.epochs)
    criterion = nn.BCEWithLogitsLoss()
    
    best_val_loss = float('inf')
    best_state = None
    patience_counter = 0
    
    history = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
        "val_f1": [],
        "val_auc": [],
        "lr": []
    }
    
    for epoch in range(config.epochs):
        # ── Train ──
        model.train()
        train_loss = 0
        train_preds = []
        train_labels = []
        
        for features, labels, masks in train_loader:
            features = features.to(config.device)
            labels = labels.to(config.device)
            masks = masks.to(config.device)
            
            optimizer.zero_grad()
            logits = model(features)
            loss = criterion(logits, labels)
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
                features = features.to(config.device)
                labels = labels.to(config.device)
                masks = masks.to(config.device)
                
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
        val_f1 = f1_score(val_labels, val_preds)
        val_auc = auc(roc_curve(val_labels, val_probs)[0], roc_curve(val_labels, val_probs)[1])
        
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
        
        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
            
            # Also save current threshold (use 0.5 as initial)
            metadata["threshold"] = 0.5
        else:
            patience_counter += 1
            if patience_counter >= config.early_stop_patience:
                print(f"  Early stopping at epoch {epoch+1}")
                break
    
    # Load best model
    if best_state is not None:
        model.load_state_dict(best_state)
    
    return model, history


def find_threshold(model, loader, config, steps=50):
    """Find optimal threshold using validation set."""
    model.eval()
    all_labels = []
    all_probs = []
    
    with torch.no_grad():
        for features, labels, masks in loader:
            features = features.to(config.device)
            masks = masks.to(config.device)
            logits = model(features)
            probs = torch.sigmoid(logits).detach().cpu().numpy()
            all_probs.extend(probs)
            all_labels.extend(labels.detach().numpy())
    
    # Find threshold that maximizes F1
    best_f1 = 0
    best_threshold = 0.5
    for t in np.linspace(0.1, 0.9, steps):
        preds = (np.array(all_probs) > t).astype(float)
        f1 = f1_score(all_labels, preds)
        if f1 > best_f1:
            best_f1 = f1
            best_threshold = t
    
    return best_threshold, best_f1


# ─── Main ────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Train HOUND wake word classifier")
    parser.add_argument("positive_dir", help="Directory with hound_*.wav files")
    parser.add_argument("negative_dir", help="Directory with negative (non-HOUND) audio files")
    parser.add_argument("output_dir", nargs="?", default=".", help="Output directory")
    args = parser.parse_args()
    
    os.makedirs(args.output_dir, exist_ok=True)
    print("=" * 60)
    print("HOUND Wake Word Classifier Training")
    print("=" * 60)
    print(f"  Device: {Config.device}")
    print(f"  Positive samples dir: {args.positive_dir}")
    print(f"  Negative samples dir: {args.negative_dir}")
    print(f"  Output: {args.output_dir}")
    print()
    
    # ── Load files ──
    pos_files = sorted(glob.glob(os.path.join(args.positive_dir, "hound_*.wav")))
    neg_files = sorted(glob.glob(os.path.join(args.negative_dir, "neg_*.wav")))
    
    if not pos_files:
        print(f"ERROR: No positive samples found in {args.positive_dir}")
        sys.exit(1)
    
    if not neg_files:
        print(f"ERROR: No negative samples found in {args.negative_dir}")
        sys.exit(1)
    
    print(f"  Positive samples: {len(pos_files)}")
    print(f"  Negative samples: {len(neg_files)}")
    print(f"  Total: {len(pos_files) + len(neg_files)}")
    print()
    
    # ── Create dataset ──
    all_files = pos_files + neg_files
    all_labels = [1] * len(pos_files) + [0] * len(neg_files)
    # Shuffle
    indices = np.random.permutation(len(all_files))
    all_files = [all_files[i] for i in indices]
    all_labels = [all_labels[i] for i in indices]
    
    dataset = WakeWordDataset(all_files, all_labels, Config)
    
    # Split
    n_total = len(all_labels)
    n_val = int(n_total * Config.val_split)
    n_test = int(n_total * Config.test_split)
    n_train = n_total - n_val - n_test
    
    train_dataset = WakeWordDataset(
        all_files[:n_train], all_labels[:n_train], Config
    )
    val_dataset = WakeWordDataset(
        all_files[n_train:n_train+n_val], all_labels[n_train:n_train+n_val], Config
    )
    test_dataset = WakeWordDataset(
        all_files[n_train+n_val:], all_labels[n_train+n_val:], Config
    )
    
    print(f"  Train: {n_train}, Val: {n_val}, Test: {n_test}")
    print()
    
    # Compute dataset-level normalization
    print("  Computing feature normalization...")
    mean, std = compute_dataset_norm(dataset)
    print(f"    Mean: {mean:.6f}, Std: {std:.6f}")
    
    # Apply normalization to all features
    for ds_name, ds in [("train", train_dataset), ("val", val_dataset), ("test", test_dataset)]:
        for i in range(len(ds)):
            if ds.valid[i]:
                ds.features[i] = (ds.features[i] - mean) / std
    
    # ── Create dataloaders ──
    train_loader = DataLoader(train_dataset, batch_size=Config.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=Config.batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=Config.batch_size, shuffle=False)
    
    # ── Build model ──
    print()
    print("  Building model...")
    model = HoundClassifier(Config)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"    Parameters: {total_params:,}")
    print(f"    Architecture: LSTM({Config.lstm_layers} layers, hidden={Config.lstm_hidden}) → FC({Config.fc_hidden}) → binary")
    print()
    
    # ── Train ──
    print("  Training...")
    metadata = {
        "architecture": {
            "type": "LSTM",
            "n_mfcc": Config.n_mfcc,
            "lstm_hidden": Config.lstm_hidden,
            "lstm_layers": Config.lstm_layers,
            "fc_hidden": Config.fc_hidden,
            "total_params": total_params,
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
        },
        "audio": {
            "sample_rate": Config.sample_rate,
            "hop_length": Config.hop_length,
            "n_mels": Config.n_mels,
            "n_fft": Config.n_fft,
            "max_frames": Config.max_frames,
        }
    }
    
    model, history = train_model(model, train_loader, val_loader, Config, metadata)
    print()
    
    # ── Find threshold ──
    print("  Optimizing threshold...")
    threshold, best_f1 = find_threshold(model, val_loader, Config)
    metadata["threshold"] = float(threshold)
    print(f"    Optimal threshold: {threshold:.3f} (Val F1: {best_f1:.3f})")
    
    # ── Test evaluation ──
    print()
    print("  Evaluating on test set...")
    model.eval()
    test_labels = []
    test_probs = []
    test_masks = []
    
    with torch.no_grad():
        for features, labels, masks in test_loader:
            features = features.to(Config.device)
            logits = model(features)
            probs = torch.sigmoid(logits).detach().cpu().numpy()
            test_probs.extend(probs)
            test_labels.extend(labels.detach().numpy())
            test_masks.extend(masks.detach().numpy())
    
    test_preds = (np.array(test_probs) > threshold).astype(float)
    test_acc = accuracy_score(test_labels, test_preds)
    test_precision = precision_score(test_labels, test_preds)
    test_recall = recall_score(test_labels, test_preds)
    test_f1 = f1_score(test_labels, test_preds)
    test_auc = auc(roc_curve(test_labels, test_probs)[0], roc_curve(test_labels, test_probs)[1])
    
    print(f"    Accuracy:  {test_acc:.3f}")
    print(f"    Precision: {test_precision:.3f}")
    print(f"    Recall:    {test_recall:.3f}")
    print(f"    F1:        {test_f1:.3f}")
    print(f"    AUC:       {test_auc:.3f}")
    
    # False positive rate
    neg_indices = [i for i, l in enumerate(test_labels) if l == 0]
    fp_rate = sum(1 for i in neg_indices if test_preds[i] > 0) / max(len(neg_indices), 1)
    print(f"    False positive rate (threshold): {fp_rate:.3f}")
    
    # ── Save model ──
    print()
    print("  Saving model...")
    
    # Export to ONNX
    model.eval()
    dummy_input = torch.zeros(1, Config.max_frames, Config.n_mfcc)
    
    # Find a valid test sample to get mask
    for i, (feat, label, mask) in enumerate(test_loader):
        if mask.sum() > 0:
            dummy_input = feat[:1].to(Config.device) if i == 0 else dummy_input
            break
    dummy_input = dummy_input.to(Config.device)  # keep on model device for ONNX export
    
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
    with open(os.path.join(args.output_dir, "hound_metadata.json"), "w") as f:
        json.dump(metadata, f, indent=2)
    print(f"    Metadata: hound_metadata.json")
    
    # Save evaluation report
    with open(os.path.join(args.output_dir, "evaluation_report.txt"), "w") as f:
        f.write("HOUND Wake Word Classifier — Evaluation Report\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"Architecture: LSTM({Config.lstm_layers}L, {Config.lstm_hidden}h) → FC({Config.fc_hidden}) → binary\n")
        f.write(f"Parameters: {total_params:,}\n")
        f.write(f"Device: {Config.device}\n")
        f.write(f"Threshold: {threshold:.3f}\n\n")
        f.write("Training Data:\n")
        f.write(f"  Positive (HOUND):  {len(pos_files)} samples\n")
        f.write(f"  Negative (other):  {len(neg_files)} samples\n\n")
        f.write("Test Set Results:\n")
        f.write(f"  Accuracy:  {test_acc:.3f}\n")
        f.write(f"  Precision: {test_precision:.3f}\n")
        f.write(f"  Recall:    {test_recall:.3f}\n")
        f.write(f"  F1:        {test_f1:.3f}\n")
        f.write(f"  AUC:       {test_auc:.3f}\n")
        f.write(f"  False positive rate: {fp_rate:.3f}\n\n")
        f.write("Training History (best epoch):\n")
        best_epoch = np.argmin(history["val_loss"])
        f.write(f"  Epoch: {best_epoch + 1}\n")
        f.write(f"  Train Loss: {history['train_loss'][best_epoch]:.4f}\n")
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
